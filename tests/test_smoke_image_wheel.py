"""Failure controls for the opt-in live image test; no model or worker needed."""

import importlib.util
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

spec = importlib.util.spec_from_file_location(
    "smoke_image_wheel", Path(__file__).resolve().parents[1] / "packaging/smoke_image_wheel.py"
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


@pytest.fixture
def rows():
    return {
        name: {"prompt": 527, "cached": cached}
        for name, cached in (
            ("seed", 0),
            ("exact", 526),
            ("reencoded", 526),
            ("shared", 512),
            ("changed", 256),
        )
    }


def test_cache_controls(rows):
    smoke.check_cache(rows, 8)
    for row in rows.values():
        row["cached"] = 0
    smoke.check_cache(rows, 0)
    rows["reencoded"]["cached"] = 1
    with pytest.raises(ValueError, match="cache off"):
        smoke.check_cache(rows, 0)


@pytest.mark.parametrize(
    ("case", "cached"),
    [
        ("seed", 1),
        ("exact", 0),
        ("reencoded", 256),
        ("shared", 256),
        ("shared", 511),
        ("changed", 257),
        ("changed", 270),
        ("changed", 526),
        ("changed", 0),
    ],
)
def test_broken_cache_cannot_pass(rows, case, cached):
    rows[case]["cached"] = cached
    with pytest.raises(ValueError):
        smoke.check_cache(rows, 8)


def test_swapped_worker_is_not_the_installed_wheel(tmp_path, monkeypatch):
    package = tmp_path / "muse_glimmer"
    monkeypatch.setattr(smoke, "sys", SimpleNamespace(flags=SimpleNamespace(isolated=True)))
    monkeypatch.setattr(smoke.sysconfig, "get_path", lambda key: str(tmp_path))
    monkeypatch.setattr(smoke.runtime, "__file__", str(package / "runtime.py"))
    monkeypatch.setattr(smoke, "version", lambda _: "fixture")
    worker = package / "_native/muse_glimmer_batching_worker"
    wheel = tmp_path / "fixture.whl"
    with ZipFile(wheel, "w") as archive:
        for path in (
            worker,
            tmp_path / "fixture.dist-info/METADATA",
            tmp_path / "fixture.dist-info/WHEEL",
        ):
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"fixture")
            archive.write(path, path.relative_to(tmp_path))
    assert smoke.verify_install(wheel)["worker_sha256"] == sha256(b"fixture").hexdigest()
    worker.write_bytes(b"changed")
    with pytest.raises(ValueError, match="installed file differs"):
        smoke.verify_install(wheel)


@pytest.mark.parametrize("platform_name,expected_mode,drafts", [
    ("linux", "--no-dflash", "0"), ("darwin", "--dflash", "7"),
])
def test_image_server_mode_and_required_companions(tmp_path, monkeypatch, vision_pte, platform_name, expected_mode, drafts):
    name = "model.pte" if platform_name == "linux" else "muse-glimmer-k-quant-17G-128K-text-image-dflash2-metal.pte"
    model = tmp_path / name
    model.write_bytes(vision_pte)
    model.with_name("pos_embed.bin").touch()
    monkeypatch.setattr(smoke.sys, "platform", platform_name)
    if platform_name == "linux":
        with pytest.raises(ValueError, match="aoti_cuda_blob.ptd"):
            smoke.server_command(model, 8, 1234)
        model.with_name("aoti_cuda_blob.ptd").touch()
    cmd = smoke.server_command(model, 8, 1234)
    assert expected_mode in cmd and cmd[cmd.index("--dflash-n-draft") + 1] == drafts
    model.with_name("pos_embed.bin").unlink()
    with pytest.raises(ValueError, match="vision-enabled PTE"):
        smoke.server_command(model, 8, 1234)


def test_stale_color_cannot_pass():
    smoke.check_color(" Blue.\n", "blue")
    with pytest.raises(ValueError):
        smoke.check_color("Red", "blue")
