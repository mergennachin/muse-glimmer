"""Optional, same-pin Mac worker build. Apply only in build_native's disposable snapshot."""

import hashlib
import os
import subprocess
from pathlib import Path

PIN = "799098d28233ec11cba62c57a3484d48185f741f"
MLX_PIN = "14dc9c673bce9a51dca4e58f5b2ccae80736431d"
PATCH = Path(__file__).resolve().with_name("patches") / "mlx-14dc9c6-metal-jit-cache.patch"
PATCH_SHA256 = "76bb94607949eef197d28408afc530b81ee03b22d8562779c8f7ee7861b15f91"
PREIMAGE = "81a0502f4857990d37c4184c06a112b183973bfc55ef187f06a77567f0803797"
POSTIMAGE = "e8b4ac2556f735c0f6dea69aaebb9fffd039a14b30386106fb775b78dd18dc7b"
BUILD_TAG = "1metaljit"


def selected(target, revision):
    if target != ("Darwin", "arm64"):
        return False
    setting = os.environ.get("MUSE_GLIMMER_BUILD_METAL_JIT_CACHE", "0")
    if setting not in {"0", "1"}:
        raise ValueError("MUSE_GLIMMER_BUILD_METAL_JIT_CACHE must be 0 or 1")
    if setting == "0":
        return False
    if revision != PIN or hashlib.sha256(PATCH.read_bytes()).hexdigest() != PATCH_SHA256:
        raise ValueError("Metal JIT patch does not match the pinned ExecuTorch revision or digest")
    return True


def metadata():
    return {"mlx_revision": MLX_PIN, "patch": PATCH.name, "sha256": PATCH_SHA256}


def apply_in_snapshot(snapshot):
    mlx = snapshot / "backends/mlx/third-party/mlx"
    device = mlx / "mlx/backend/metal/device.cpp"
    if not device.resolve().is_relative_to(snapshot.resolve()) or device.is_symlink():
        raise ValueError("Metal JIT patch destination escapes disposable snapshot")
    if hashlib.sha256(device.read_bytes()).hexdigest() != PREIMAGE:
        raise ValueError("Unexpected MLX device.cpp; refusing the Metal JIT patch")
    # Don't let Git discover a containing worktree and silently skip the patch.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(mlx.parent.resolve())}
    subprocess.run(["git", "apply", "--check", str(PATCH)], cwd=mlx, check=True, env=env)
    subprocess.run(["git", "apply", str(PATCH)], cwd=mlx, check=True, env=env)
    if hashlib.sha256(device.read_bytes()).hexdigest() != POSTIMAGE:
        raise ValueError("Patched MLX device.cpp digest mismatch")
