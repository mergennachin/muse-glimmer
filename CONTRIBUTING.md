# Building and testing muse-glimmer

Most users should install the preview wheel as described in the [README](README.md). To build from source, install the prerequisites for your platform first.

## Apple silicon

Use macOS 26.2 or newer. Install Xcode, accept its license, and install the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

## Linux

The Linux package requires glibc 2.34+, an x86-64-v2 CPU, and an NVIDIA driver that supports CUDA 13.2. The default CUDA model was tested on an 80 GB A100; its shared-memory requirement exceeds what Ada GPUs support. Building from source also requires Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime.

## Install from a checkout

```sh
git clone --recursive https://github.com/mergennachin/muse-glimmer.git
cd muse-glimmer
pip install -e .
```

## Test a Metal image wheel

Install the exact wheel you want to test in a clean Python environment. From the checkout, point the smoke test at the wheel and a downloaded image export. Keep its `.pte` and `pos_embed.bin` together.

```sh
python -I packaging/smoke_image_wheel.py --wheel "$WHEEL" \
  --model "/path/to/muse-glimmer-k-quant-17G-128K-text-image-dflash2-metal" \
  --output /path/to/new-test-results --also-cache-off
```

The test starts its own server, sends red and blue images in separate sessions, and checks that repeated inputs reuse the prefix without returning a stale answer when pixels change. It does not download model weights. For custom exports, see the [ExecuTorch export guide](https://github.com/pytorch/executorch/blob/799098d28233ec11cba62c57a3484d48185f741f/examples/models/muse-glimmer/BATCHING_SERVING.md#export).
