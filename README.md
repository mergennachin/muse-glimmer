# muse-glimmer

Run [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/) on your own machine. No API key needed.

## Get started

With Python 3.11 or newer:

```sh
pip install --pre muse-glimmer
muse-glimmer pull 1.0
muse-glimmer serve
```

On an Apple silicon Mac (macOS 26.2+), the default model handles text and images and downloads about 21.2 GB. On [supported NVIDIA Linux systems](CONTRIBUTING.md#linux), the default is text-only. To see what your installed version offers, run `muse-glimmer pull 1.0 --list`.

## Ask a question

Leave the server running and open Python in another terminal:

```python
from muse_glimmer import Glimmer

g = Glimmer()
print(g.generate("Why is the sky blue?"))

# On Mac, try a JPEG or PNG of your own:
print(g.generate("What’s in this photo?", image="photo.jpg"))
```

For OpenAI-compatible apps, use `http://127.0.0.1:8000/v1` and model `muse-glimmer-30B`. Press **Ctrl+C** in the server terminal to stop it.

## Prefer a chat window or coding agent?

For browser chat, run these **instead of** `muse-glimmer serve`:

```sh
uv tool install --python 3.12 open-webui==0.13.3
muse-glimmer serve --launch open-webui
```

Open WebUI opens at `http://127.0.0.1:8080`. To use an installed coding agent instead, run `muse-glimmer serve pi` (or replace `pi` with `muse`, `omp`, `hermes`, or `opencode`).

[Server settings](default_config.toml) · [Build from source](CONTRIBUTING.md)
