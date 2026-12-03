# Optional macOS Metal compiler-cache workaround

Most installs should use the normal worker. Some sandboxed Apple Silicon hosts can read the precompiled metallib but Metal runtime compilation cannot write its module cache (e.g. `monolithic_metal.pcm`). Setting `MLX_METAL_JIT_CACHE_DIR` alone **does not** change a stock worker. This opt-in, local-only build retains the same artifact ABI and pinned source; it is not a requirement for image/DFlash support.

On an arm64 Mac with a configured source-build environment (including the pinned PyTorch), select an Xcode with a functioning Metal compiler. From a disposable package checkout, with enough free space for all sources, compilation, and wheel staging:

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun --sdk macosx metal --version
export MUSE_GLIMMER_BUILD_METAL_JIT_CACHE=1
export MUSE_GLIMMER_BUILD_CACHE="$PWD/../metaljit-native-build"
export CMAKE_BUILD_PARALLEL_LEVEL=8
python -m build --wheel --no-isolation --outdir ../local-wheels .
python packaging/check_wheel.py ../local-wheels/*-1metaljit-py3-none-macosx_26_0_arm64.whl
```

The build flag is ignored on Linux. The Mac hook fails on a different ExecuTorch revision, MLX source preimage, or patch digest. It patches only the disposable MLX source copy, not the registered submodule. A patch-specific build cache key and `1metaljit` wheel build tag keep it distinct from stock. The wheel's `_vendor/provenance.json` records the ExecuTorch revision, MLX revision and patch SHA-256. Do not publish this host-workaround wheel. Timestamps, absolute paths and compiler version can affect artifact digests between builds.

Before **approved** runtime testing, install the exact local wheel by path into the intended environment (use `--force-reinstall --no-deps` in an existing same-version environment with its dependencies already installed). Export the same `DEVELOPER_DIR`; create a new private cache and export `MLX_METAL_JIT_CACHE_DIR` pointing to it before starting the server. Unset the runtime variable to retain the original Metal API compiler. The workaround uses `/usr/bin/xcrun` with arguments, not a shell; supports safe and fast math; rejects relaxed math. It does not change host security settings. Failed compilations can leave generated kernel source under the private cache. Do not share the cache.

Known exact pairing for this hook: ExecuTorch `799098d28233ec11cba62c57a3484d48185f741f`; MLX `14dc9c673bce9a51dca4e58f5b2ccae80736431d`; patch SHA-256 `76bb94607949eef197d28408afc530b81ee03b22d8562779c8f7ee7861b15f91`. On macOS 27 the pinned MLX selects Metal 4.1; the external compiler must support it. Deploy target for the static worker and bundled base metallib remains 26.2.
