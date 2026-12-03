# muse-glimmer

Serve [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/) locally. Development preview.

**Supported platforms:** macOS 26.2+ on Apple silicon and Linux with glibc 2.34+, an x86-64-v2 CPU, and an NVIDIA driver supporting CUDA 13.2. Requires Python 3.11+.
The CUDA model was tested on an 80 GB A100 and exceeds Ada GPUs’ shared-memory limit.

## Quickstart

```sh
pip install --pre muse-glimmer
muse-glimmer pull 1.0
muse-glimmer serve
```

Serves at `http://127.0.0.1:8000` with a live terminal HUD. **Ctrl+C** stops it.

<details>
<summary>Create a Python environment (Conda or uv)</summary>

With Conda:

```sh
conda create -yn glimmer python=3.12
conda activate glimmer
```

Or [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
```

</details>

<details>
<summary>Install from source</summary>

Linux builds require Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime.
On macOS, set up Xcode with the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

```sh
git clone --recursive https://github.com/mergennachin/muse-glimmer.git
cd muse-glimmer
pip install -e .
```

</details>

## Python client

`generate` returns text. `chat` takes a message history and returns an OpenAI-style completion.

```python
from muse_glimmer import Glimmer

g = Glimmer(timings=True)
prompt = "Name a coffee shop on the moon. Reply with just the name."
name = g.generate(prompt)
print(name)

g2 = Glimmer()
messages = [
    {"role": "user", "content": prompt},
    {"role": "assistant", "content": name},
    {"role": "user", "content": "Give that shop a one-line tagline."},
]
print(g2.chat(messages)["choices"][0]["message"]["content"])
```

Save as `foo.py` and run `muse-glimmer serve foo.py`. See `examples/generate.py` for options.

## Image input (Apple silicon)

On Apple silicon, `muse-glimmer pull 1.0` selects **`muse-glimmer-k-quant-17G-128K-text-image-dflash2-metal`** by default. The download is about 21.2 GB and includes the PTE and its required `pos_embed.bin`. `muse-glimmer serve` then accepts text or a single image and uses DFlash2 automatically. Restart an already-running server to switch models.

Use `--variant muse-glimmer-k-quant-dynamic-128K-text-image-dflash2-metal` for the larger Dynamic image model, or `--variant muse-glimmer-k-quant-17G-128K-text-dflash2-metal` for the previous text-only default. `muse-glimmer pull 1.0 --list` shows which variant your installed package recommends. On Linux/CUDA, the default is unchanged.

To serve a local vision-enabled **off-graph** DFlash2 export, keep `<variant>.pte` and `pos_embed.bin` in the same directory. Legacy in-graph image PTEs are incompatible with the batching worker:

```sh
muse-glimmer serve --model /path/to/vision-dflash2-export --dflash
```

For a locally built **solo** image export, use `--no-dflash` instead. See the [ExecuTorch batching export instructions](https://github.com/pytorch/executorch/blob/799098d28233ec11cba62c57a3484d48185f741f/examples/models/muse-glimmer/BATCHING_SERVING.md#export) for `--mmproj` and `--use-offgraph-kv-cache`. With the server running:

```python
from muse_glimmer import Glimmer

g = Glimmer()
print(g.generate("What color is the bus?", image="street.jpg"))
```

`image=` accepts a local JPEG or PNG path or the encoded file bytes. For `chat`, put `g.image_part("street.jpg")` in the user message’s `content` list before `{"type": "text", "text": "What color is the bus?"}`. The server accepts one inline image per submitted history, up to 20 MiB; resubmit it with the history on later turns. With prefix caching enabled, keeping the image and preceding text unchanged allows a new question to reuse that prefix. The model catalog's default CUDA export is also text-only.

## Coding agents

Install [Muse](https://dev.meta.ai/products/muse-code), [Pi](https://github.com/earendil-works/pi),
[Oh My Pi](https://omp.sh), [Hermes Agent](https://hermes-agent.nousresearch.com/),
or [OpenCode](https://opencode.ai), then launch from your project directory:

```sh
muse-glimmer serve muse
```

Replace `muse` with `pi`, `omp`, `hermes`, or `opencode` as needed.
No API key is needed. Exiting the agent stops the server.

<img src="img/muse-code-demo.png" alt="Muse coding agent building a Pomodoro timer with Muse Glimmer" width="600">

## Chat UI

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, set up and launch [Open WebUI](https://openwebui.com/):

```sh
uv tool install --python 3.12 open-webui==0.13.3
muse-glimmer serve --launch open-webui
```

Your browser opens at `http://127.0.0.1:8080`. Chats are saved locally. **Ctrl+C** stops both servers.

<img src="img/open-webui-demo.png" alt="Chatting with Muse Glimmer in Open WebUI" width="600">

## Smoke test

With the server running, open another terminal:

```sh
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-30B",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 512,
    "temperature": 0.7
  }'
```

To regression-test a local image export from the source checkout, use a clean environment with the exact wheel installed. This starts a private server and its bundled worker, sends generated red/blue PNGs, and checks cross-session cache hits after each named session is deleted. It does not download weights. Add `--also-cache-off` to repeat on a fresh worker with caching disabled.

```sh
python -I packaging/smoke_image_wheel.py --wheel "$WHEEL" \
  --model "/path/to/muse-glimmer-k-quant-17G-128K-text-image-dflash2-metal" \
  --output /path/to/new-test-results
```

## Options

For model selection, downloads, and server options:

```sh
muse-glimmer pull --help
muse-glimmer serve --help
```

[default_config.toml](default_config.toml) documents the configuration settings.
