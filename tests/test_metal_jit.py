"""This workaround is a package-build option, not a host or model option."""

import runpy
from pathlib import Path

import pytest

HOOK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/metal_jit.py"))


def test_opt_in_and_pin(monkeypatch):
    mac = ("Darwin", "arm64")
    key = "MUSE_GLIMMER_BUILD_METAL_JIT_CACHE"
    monkeypatch.delenv(key, raising=False)
    assert not HOOK["selected"](mac, "unrelated")
    monkeypatch.setenv(key, "1")
    assert HOOK["selected"](mac, HOOK["PIN"])
    assert not HOOK["selected"](("Linux", "x86_64"), "unrelated")
    with pytest.raises(ValueError, match="revision or digest"):
        HOOK["selected"](mac, "unrelated")
    monkeypatch.setenv(key, "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        HOOK["selected"](mac, HOOK["PIN"])


def test_refuses_drift_and_symlink(tmp_path):
    snapshot = tmp_path / "snapshot"
    device = snapshot / "backends/mlx/third-party/mlx/mlx/backend/metal/device.cpp"
    device.parent.mkdir(parents=True)
    device.write_text("changed")
    with pytest.raises(ValueError, match="Unexpected MLX"):
        HOOK["apply_in_snapshot"](snapshot)
    other = tmp_path / "other"
    other.write_text("do not modify")
    device.unlink()
    device.symlink_to(other)
    with pytest.raises(ValueError, match="escapes"):
        HOOK["apply_in_snapshot"](snapshot)
    assert other.read_text() == "do not modify"
