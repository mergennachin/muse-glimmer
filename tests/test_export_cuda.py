"""Exercise the packaging CLI with real files and hashing but no SDK, compiler, or GPU."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "packaging/export_cuda.py"
TEXT = "muse-glimmer-k-quant-17G-128K-text-solo-cuda"
IMAGE = "muse-glimmer-k-quant-17G-128K-text-image-solo-cuda"


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("export_cuda", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = tmp_path
    checkpoint = tmp_path / "local-weights.gguf"
    projector = tmp_path / "local-projector.gguf"
    for path, prefix in [(checkpoint, "SOURCE"), (projector, "MMPROJ")]:
        payload = path.name.encode()
        path.write_bytes(payload)
        setattr(module, prefix + "_BYTES", len(payload))
        setattr(module, prefix + "_SHA256", hashlib.sha256(payload).hexdigest())

    source = tmp_path / "sdk"
    metadata = {"repository": "https://github.com/pytorch/executorch", "revision": "a" * 40}
    scripts = {
        str(tmp_path / "packaging/source.py"): {
            "source_checkout": lambda: source, "source_metadata": lambda: metadata,
        },
        str(source / "torch_pin.py"): {"TORCH_VERSION": "2.15.0"},
    }
    module.runpy = SimpleNamespace(run_path=scripts.__getitem__)
    module.prepare_sdk = Mock()
    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="2.15.0+cu132", version=SimpleNamespace(cuda="13.2"),
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "Mock GPU",
                             get_device_capability=lambda: (8, 0)),
    ))
    files = {"model.pte": b"program", "aoti_cuda_blob.ptd": b"weights", "pos_embed.bin": b"table"}

    def export_solo(cmd, *, cwd, env, check):
        assert cwd == source and check
        directory = Path(cmd[cmd.index("--output-dir") + 1])
        for name, payload in files.items():
            if name != "pos_embed.bin" or "--mmproj" in cmd:
                (directory / name).write_bytes(payload)

    run = Mock(side_effect=export_solo)
    module.subprocess = SimpleNamespace(run=run, check_output=Mock(return_value="CUDA 13.2"))
    return SimpleNamespace(module=module, checkpoint=checkpoint, projector=projector,
                           run=run, files=files)


@pytest.mark.parametrize("vision", [False, True], ids=["text-default", "image-opt-in"])
def test_cli_recipe_and_public_provenance(sdk, vision):
    module = sdk.module
    cli = ["--checkpoint", str(sdk.checkpoint)]
    local_inputs = ["--gguf", str(sdk.checkpoint)]
    public_inputs = ["--gguf", module.SOURCE_FILE]
    source_files = {module.SOURCE_FILE: sdk.checkpoint}
    if vision:
        cli += ["--mmproj", str(sdk.projector)]
        local_inputs += ["--mmproj", str(sdk.projector), "--max-vision-patches", "4096"]
        public_inputs += ["--mmproj", module.MMPROJ_FILE, "--max-vision-patches", "4096"]
        source_files[module.MMPROJ_FILE] = sdk.projector

    module.main(cli)
    variant = IMAGE if vision else TEXT
    directory = module.ROOT / "dist/models" / variant
    command, = sdk.run.call_args.args
    recipe = ["--backend", "cuda", "--activation-dtype", "bfloat16", "--use-offgraph-kv-cache",
              "--max-seq-len", "131072", "--max-step-tokens", "512", "--max-cells", "131072",
              "--kv-layout", "sequence", "--max-kv-seqs", "16", "--forward-sizes", "1,4"]
    assert command[command.index(module.MODULE) + 1:-1] == [*local_inputs, *recipe, "--output-dir"]

    raw = (directory / "provenance.json").read_text()
    assert str(module.ROOT) not in raw
    assert sdk.checkpoint.name not in raw and sdk.projector.name not in raw
    provenance = json.loads(raw)
    assert provenance["export_command"] == ["-m", module.MODULE, *public_inputs,
                                             *recipe, "--output-dir", "."]
    assert provenance["vision"] is vision and provenance["dflash"] is False
    assert provenance["max_vision_patches"] == (4096 if vision else None)
    assert provenance["source_files"] == {
        name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in source_files.items()
    }
    artifacts = {f"{variant}.pte": b"program", "aoti_cuda_blob.ptd": b"weights"}
    if vision:
        artifacts["pos_embed.bin"] = b"table"
    assert {p.name for p in directory.iterdir()} == {*artifacts, "provenance.json"}
    for name, data in artifacts.items():
        assert (directory / name).read_bytes() == data
    assert {item["file"]: (item["bytes"], item["sha256"]) for item in provenance["artifacts"]} == {
        name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in artifacts.items()
    }


@pytest.mark.parametrize("input_name", ["checkpoint", "projector"])
@pytest.mark.parametrize("failure", ["size", "digest"])
def test_rejects_unpinned_input_before_sdk_build(sdk, tmp_path, input_name, failure):
    path = getattr(sdk, input_name)
    path.write_bytes(b"" if failure == "size" else b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="does not match pinned"):
        sdk.module.export(sdk.checkpoint, tmp_path / "output", mmproj=sdk.projector)
    sdk.module.prepare_sdk.assert_not_called()
    sdk.run.assert_not_called()


@pytest.mark.parametrize("name", ["model.pte", "aoti_cuda_blob.ptd", "pos_embed.bin"])
@pytest.mark.parametrize("failure", ["missing", "empty"])
def test_incomplete_image_export_is_not_published(sdk, tmp_path, name, failure):
    if failure == "missing":
        del sdk.files[name]
    else:
        sdk.files[name] = b""
    output = tmp_path / "custom"
    with pytest.raises(RuntimeError, match=name):
        sdk.module.export(sdk.checkpoint, output, mmproj=sdk.projector)
    assert not list(output.iterdir())


@pytest.mark.parametrize("name", ["old.pte", "other.ptd", "pos_embed.bin", "provenance.json"])
def test_refuses_existing_artifacts_even_for_text(sdk, tmp_path, name):
    output = tmp_path / "existing"
    output.mkdir()
    (output / name).write_bytes(b"keep")
    with pytest.raises(ValueError, match="already contains artifacts"):
        sdk.module.main(["--checkpoint", str(sdk.checkpoint), "--output-dir", str(output)])
    assert (output / name).read_bytes() == b"keep"
    sdk.module.prepare_sdk.assert_not_called()
    sdk.run.assert_not_called()
