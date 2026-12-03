# CUDA release handoff

CUDA 13.2 build and serving support and the Linux workflow are implemented.
Shared releases require both Mac and CUDA wheels. The Linux workflow audits
the native payload and emits a `manylinux_2_34_x86_64` wheel. Model version
`1.0` defaults to 17G DFlash2 on Linux. Both 17G and Dynamic are available
with DFlash2 (131,056-token context) or text-solo (131,072). Use [RELEASING.md](RELEASING.md)
for the manual Linux validation workflow and the shared release pipeline. Keep
the top-level README limited to working user flows.

## Local validation status

All four checkpoints passed A100 validation with static widths 1, 2, 4, 8, 16,
32 and 64, dynamic widths 65 and 512, and eight concurrent short requests.
Each checkpoint's `provenance.json` records its export command, context checks,
tool-calling smoke test and timings.
[Published checkpoints](https://huggingface.co/SocialLocalMobile/Muse-Glimmer-30B-ExecuTorch-PTE/tree/59b51f6dac8f13920ef8fef494210dc1da2339bc)

The wheel bundles `libstdc++` and `libgcc`. Source builds use PyTorch
2.15.0+cu132 for code generation and native headers. Wheel installation
and serving run without PyTorch.

## Known limitations

- **GPU compatibility.** The checkpoints include native SM80 code and
  `compute_80` PTX with a 101,376-byte Triton shared-memory cap per block.
  GPU validation covers the A100. Ada and RTX 5090 remain untested.
- **ELF symbol versions.** The wheel checker catches missing library names but
  can accept a missing symbol version. For example, `ldd` can report
  `GLIBCXX_3.4.30` missing and still exit successfully. Inspect loader
  diagnostics and exercise model loading with the bundled C++ runtime.
- **Release smoke coverage.** Linux CI passes a local model to the smoke helper,
  which sets `--context 4096`. To check the user quickstart, run
  `muse-glimmer pull 1.0` followed by `muse-glimmer serve` with the installed
  wheel. The catalog sets the DFlash2 context to 131,056 to reserve 16 draft
  tokens. Validation exercised short prompts at the context limit setting.

## Supported Linux baseline

Target modern Linux: glibc 2.34+, x86-64-v2, Python 3.11+, and an NVIDIA driver
supporting CUDA 13.2. Older-glibc support is outside the initial release scope;
rebuilding against manylinux_2_28 is not an acceptance requirement. The Linux workflow audits a raw `linux_x86_64` wheel and repairs it to
`manylinux_2_34_x86_64` before recording, attesting, or testing it.
Auditwheel's default ISA check assumes x86-64-v1, so the workflow disables that
check and uses `check_wheel.py` to enforce the x86-64-v2 maximum for the wheel.
The separately downloaded checkpoints set the AOTInductor host target to x86-64-v3.
The platform tag encodes the glibc ABI; users must also meet the documented CPU
and GPU requirements. The CUDA 13.2 build and live model smoke have been
validated on sm80.

## Reproducing the 17G text-solo export

The published checkpoints were exported with ExecuTorch `e735e903`. The commands
below run the same 17G text-solo recipe with the package's current ExecuTorch pin.

Check that `"${CUDA_HOME:-/usr/local/cuda-13.2}/bin/nvcc" --version` reports
CUDA 13.2 before starting. The exporter reads the compiler version after
writing the PTE and PTD. If that lookup fails, the
directory can contain binaries without `provenance.json`. Correct `CUDA_HOME`
and retry with a fresh `--output-dir`. The exporter refuses to overwrite existing
artifacts.

```sh
hf download meta-models/Muse-Glimmer-30B-GGUF \
  Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --revision b44f1072cf75e918a1b82a3a17b45c4389b076e7 --local-dir models
ET_CUDA_TARGET_SMEM_BYTES=101376 ATEN_CPU_CAPABILITY=avx2 TORCHINDUCTOR_CPP_MARCH=x86-64-v3 \
  python packaging/export_cuda.py --checkpoint models/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --forward-sizes 1,2,4,8,16,32,64 --max-kv-seqs 24
```

The exporter verifies the source checksum and writes the PTE, its companion
PTD, and `provenance.json`. For the cell-layout export with 131072 shared KV
cells, four live sessions, eight cached prefixes, and four capture slots leave
8191 tokens per slot after reserving one padding cell.

## Local CUDA solo image export

Download `mmproj-Muse-Glimmer-30B-Q4_K_M.gguf` from the same GGUF revision as the 17G target above. Add `--mmproj` to export a separate image-capable bundle:

```sh
ET_CUDA_TARGET_SMEM_BYTES=101376 ATEN_CPU_CAPABILITY=avx2 TORCHINDUCTOR_CPP_MARCH=x86-64-v3 \
  python packaging/export_cuda.py --checkpoint models/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf \
  --mmproj models/mmproj-Muse-Glimmer-30B-Q4_K_M.gguf
```

Keep the PTE, `aoti_cuda_blob.ptd` and `pos_embed.bin` together. With a Linux wheel installed in a clean environment on an SM80 GPU, check image answers and cross-session prefix reuse with and without caching:

```sh
python -I packaging/smoke_image_wheel.py --wheel "$WHEEL" \
  --model dist/models/muse-glimmer-k-quant-17G-128K-text-image-solo-cuda \
  --output /tmp/glimmer-image-results --also-cache-off
```

This uses four sessions at a 2,048-token context with DFlash disabled. No catalog entry or published checkpoint is required.

## Offline manylinux builder

Run `python packaging/build_manylinux.py --prepare-only` on a connected Linux
x86-64 host. It downloads the CPython 3.11 build wheels, initializes the pinned
ExecuTorch CUDA submodules, and packages their sources with the STB image and
resize headers and license from ExecuTorch's CMake pin. To supply a trusted
local copy of STB, set `MUSE_GLIMMER_STB_INCLUDE_DIR` during preparation.
Preparation records the Muse-Glimmer source fingerprint and archive checksum.
Repeat preparation after switching commits or editing the package sources.

With the manylinux image preloaded and CUDA 13.2 installed, run
`python packaging/build_manylinux.py`. The container builds from the prepared
archive with networking disabled. Use the same `--wheelhouse` path for both
commands if you override the default.

## What is already handled

- One version/tag and source commit for every platform.
- `wheel.yml` coordinates reusable platform workflows, gates publication on all
  tests, and rejects incomplete or mixed artifact sets.
- `packaging/release.py` records/checks metadata, verifies each builder's GitHub
  attestation, publishes via the existing PyPI Trusted Publisher, handles partial
  upload retries, and creates one GitHub Release with all downloads/checksums.
- Collection/publication can inspect foreign-platform wheels without installing
  or executing them. Published installation checks run on their own platform.
- `packaging/release_runner.py` can register Linux x86_64/aarch64 runners against
  the same Actions run as the Mac. `--label cuda-13_2` advertises a capability.
- The Mac build/test workflow remains independent in `mac_wheel.yml`.

## CUDA agent responsibilities

1. **Choose and verify the support baseline.** Confirm CPU architecture, actual
   CUDA toolkit version, minimum NVIDIA driver, supported GPU architectures and
   glibc baseline. `linux-x86_64-cuda-13_2` is the validated CUDA baseline's
   artifact identifier. Update the coordinator's Linux condition
   and runner labels if the final identifier changes.
2. **Implement the native/package path.** Extend `packaging/build_native.py`,
   `packaging/source.py`, `packaging/stage.py`, `packaging/native/CMakeLists.txt`,
   `setup.py` and `packaging/check_wheel.py` as needed for CUDA. Preserve the Mac
   path and the shared Python package/version. Do not ship a Metal-only payload
   under a Linux filename. Audit ELF dependencies, RPATHs and licenses; decide
   which CUDA libraries are bundled or installed as wheel dependencies. The
   NVIDIA driver remains a host requirement.
3. **Implement runtime/model selection.** Update `python/src/muse_glimmer/runtime.py`
   and `models.yaml` to select CUDA and a compatible, revision-pinned export.
   Platform keys in `models.yaml` follow Python's platform naming (for example
   `linux-x86_64`), whereas Actions artifact IDs can include the CUDA baseline.
   Preserve batching, session behavior, DFlash defaults where supported, and
   useful errors for unsupported drivers/GPUs. The model recipe lives in the
   pinned ExecuTorch submodule; coordinate any pin update for both platforms.
4. **Validate `linux_wheel.yml`.** Use a reproducible modern Linux build
   image/toolchain and the existing installed-wheel/live-model test contract.
   Audit the actual ABI and use an accepted wheel tag for PyPI publication;
   changing a filename alone does not establish manylinux compatibility.
5. **Test on real hardware.** Build from clean sources, install the wheel without
   a compiler or CUDA toolkit, start its native worker, run the full applicable
   suite on Python 3.11/3.13 and run `packaging/smoke_wheel.py` against the actual
   GPU/export. Adapt platform-specific checks in existing tests; do not remove
   shared coverage or replace live inference with mocks. Verify tool calls,
   parallel sessions, prefix reuse and disconnect recovery. After publication,
   `check_wheel.py --install` must work on the Linux runner too.
6. **Enable the platform only after these pass.** Add its entry to
   `release-platforms.json`, then run the complete non-publishing workflow with
   both machines. Mac success alone is insufficient to enable CUDA releases.

## Required workflow outputs

Within `linux_wheel.yml`, build exactly one wheel and record it:

```sh
python -m build --wheel --outdir build/raw-wheel
auditwheel repair --plat manylinux_2_34_x86_64 --only-plat --disable-isa-ext-check --wheel-dir dist build/raw-wheel/*.whl
python packaging/check_wheel.py dist/*.whl
python packaging/release.py record --platform linux-x86_64-cuda-13_2 dist
```

Attest `dist/*.whl` with the same pinned `actions/attest-build-provenance` action
as the Mac workflow. Upload `dist/*.whl`, `dist/release.json` and `dist/SHA256SUMS`
as **`muse-glimmer-linux-x86_64-cuda-13_2`**. Upload test reports separately under
`test-results-linux-x86_64-cuda-13_2-<python>`. Do not publish to PyPI from this
workflow. `record` validates the embedded `_vendor/provenance.json` against the
tagged ExecuTorch gitlink; wheels built from locally modified sources fail.

When enabling, the platform entry needs these fields (values below illustrate
structure; validate the Linux/glibc/driver requirements before filling them in):

```json
{
  "runner": ["self-hosted", "Linux", "X64", "cuda-13_2"],
  "workflow": "linux_wheel.yml",
  "wheel_tag": "py3-none-manylinux_2_34_x86_64",
  "description": "NVIDIA CUDA 13.2",
  "requirements": "glibc 2.34+, x86-64-v2 CPU, Python 3.11+, NVIDIA driver supporting CUDA 13.2"
}
```

The tag above is produced only after the ABI audit and CPU baseline check.
pip understands OS/architecture/Python tags,
**not CUDA versions**. Start with one CUDA baseline per Linux architecture;
two CUDA variants must not produce the same wheel filename or compatibility tag.
If `auditwheel` emits multiple platform tags, put the full dot-separated tag in
`wheel_tag`; collection checks it against the expanded `Tag` headers in the wheel.

## Validation and coordination

Use a review branch containing all CUDA changes. Dispatch **one** `wheel.yml`
run on that branch. Join its run ID from both machines; each downloads its own
runner archive and receives only matching jobs. The helper preserves CUDA_HOME,
CUDA_PATH and CUDACXX and adds discoverable `nvcc`/`nvidia-smi` directories to PATH.
On Linux it also forwards `MUSE_GLIMMER_CXX_RUNTIME_DIR` when the build needs
a GNU C++ runtime outside the compiler's default library directory.
Any additional build setup belongs explicitly in `linux_wheel.yml`.

The Mac must remain available for coordination and its own tests. The Linux
machine must remain available for build, tests and post-publication installation
verification. No source/version changes or manual cross-machine wheel copying
are needed during a run. Both builders use the same checked-out commit.

Do not bump/publish a new package version merely to test CUDA. First pass the
branch workflow, then coordinate one new version/tag for both platforms.
