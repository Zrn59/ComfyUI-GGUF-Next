# Docs

**English** · [Русский](../README.md)

Main pages: [README.md](../../README.md), [README.ru.md](../../README.ru.md). Changes by version: [CHANGELOG.md](../../CHANGELOG.md).

Where to start: `git clone https://github.com/Zrn59/ComfyUI-GGUF-Next` in `ComfyUI/custom_nodes`, then `pip install -r ComfyUI-GGUF-Next/requirements.txt`. Disable the original ComfyUI-GGUF first.

| Question | File |
| --- | --- |
| Which diffusion models and text encoders load; per-model options, GGUF Legacy Processing, GGUF Backend Options, GGUF Inspect, dynamic VRAM | [models.md](models.md) |
| Which quant types are supported, what they cost in time, what `compile_dequant` does | [quants.md](quants.md) |
| How 0.2 is built, what it stays compatible with (nodes, other packs, ComfyUI versions), where its results differ from 0.1.3 | [architecture.md](architecture.md) |
| How to run the tests and what they check | [testing.md](testing.md) |
| How to make your own GGUF (`convert.py`, `llama-quantize` from llama.cpp v1.1.0 with `lcpp.patch`, per-tensor `--tensor-type` overrides) | [../../tools/README.md](../../tools/README.md) |
| Licenses and third-party code | [../../NOTICE](../../NOTICE), [../../THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) |
