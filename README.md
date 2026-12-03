# ComfyUI-GGUF-Next

<div align="center">

**English** · [Русский](README.ru.md) · [Docs](docs/en/README.md) · [Документация](docs/README.md)

<br>

[![zrn59.me](https://img.shields.io/badge/⚡_Powered_by-zrn59.me-f59e0b?style=for-the-badge&labelColor=18181b)](https://zrn59.me)
[![Donate](https://img.shields.io/badge/☕_Support_/_Donate-ff5f57?style=for-the-badge&labelColor=18181b)](https://www.donationalerts.com/r/zrn59)

*Custom Bot & Web Development • Data Parsing • Isolated Docker Hosting — **[zrn59.me](https://zrn59.me)***

</div>

---

<p align="center">
  <img src="docs/screenshot-identical.png" alt="Anima generated with city96/ComfyUI-GGUF and with GGUF-Next" width="720"><br>
  Anima Q4_K_M, same workflow and seed. Left: city96/ComfyUI-GGUF. Middle: GGUF-Next. Right: the difference, 0 values differ.
</p>

GGUF loader nodes for ComfyUI. This is a fork of [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) with more quant types, more diffusion models and more text encoders. Node IDs, inputs and the category are the same, so existing workflows open unchanged. All 35 ggml storage types, 26 of them quantized, are handled in torch, on the GPU.

| | city96/ComfyUI-GGUF | ComfyUI-GGUF-Next |
| --- | --- | --- |
| Storage types handled in torch | 15, of them 12 quantized | 35 (all ggml storage types), of them 26 quantized |
| IQ1/IQ2/IQ3, TQ (Unsloth "UD" files) | numpy on the CPU, every layer, every step | torch, bit-exact with gguf-py |
| Diffusion architectures | whitelist of 12 | whatever your ComfyUI detects |
| Text encoders | T5, Llama, Qwen2.5-VL, Qwen3, Gemma 3 | + Gemma 2, Qwen2, Mistral 3, Qwen3-VL incl. 32B, ComfyUI-layout GGUFs |
| Quantized `scale_shift_table`, `modulation` | raw blocks copied into the weight | dequantized on load |
| Conv1d, Conv3d, ConvTranspose, RMSNorm | not quantized | quantized |
| Embedding lookup | whole table dequantized per call | only the looked-up rows |
| Model bigger than free RAM | copied into RAM on first load, ends up in swap | stays memory-mapped, read from the file; copied when ComfyUI detects a slow disk |
| `convert.py` / `lcpp.patch` architectures | 11 | about 30 |

On regular quants the output is the same as upstream, bit for bit. In the [benchmark](#benchmark) below that held in 268 of 269 pairs (the one other pair did not repeat on a rerun) and 91 of 91 in a second round, on 5 architectures, 2 versions of torch and of ComfyUI, 6 sets of launch flags, with LoRA and on the CPU. IQ1/IQ2/IQ3 files are the exception: they differ from upstream in the last bit, PSNR 20–40 dB, and neither is closer to the original. CLIPLoader (GGUF) gives the same image as the stock CLIPLoader.

## Benchmark

An independent benchmark: every pack ran under the same conditions (a clean ComfyUI per pack, the same workflows, models, seeds and launch flags), and every job can be reproduced from the published data. Its main goal was not to find out which pack is best, but to find where GGUF-Next falls short and what to work on next.

41 suites, 2481 jobs, 119 model files (22 diffusion models, 10 text-encoder families), GGUF-Next against city96 and nine other packs. RTX 3050 Laptop **4 GB**, **15 GB RAM**, NVMe and a 5400 rpm HDD, Linux, ComfyUI 0.42.1 and 0.46.0, 25–28 November 2026. GGUF-Next v0.1.0 (tested at `29360ec`, which adds only tests and docs), city96 `6ea2651`.

- Report, harness, the workflow of every job, logs and timings: [Zrn59/ComfyUI-GGUF-Next-benchmark](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark).
- Full package with every image, latent and video (6.7 GB): [Hugging Face](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark).
- `bash verify/run_all.sh` recomputes every table from the raw outputs, with no GPU and no models, in about 1.5 minutes.

### Speed

| Scenario | city96 | GGUF-Next | |
| --- | --- | --- | --- |
| Anima Q4_K_M 512², s/step | 0.683 | **0.617** | 11% faster |
| Anima Q4_K_M 1024², s/step | 1.750 | **1.691** | 3.5% faster |
| Z-Image, Flux Q4, Wan 2.2 5B, model fits in RAM | | | level (±1%) |
| Anima IQ3_XXS (synthetic), s/step | 49.7 | **2.03** | 24× |
| Anima TQ1_0 / TQ2_0 (synthetic), s/step | 13.8 / 10.4–11.1 | **1.88 / 1.59** | 6.5–7.3× |
| Qwen3-4B UD-IQ1_S text encoder, s | 43.8 | **10.8** | 4× |
| LTX-2.5 22B Q4_K_M (15.7 GB file, 15 GB RAM), whole 8-step sampling | 435–482 s | **129–229 s** | 2–3.7× |
| LTX-2.5 full two-stage template, 1280×704×97 | 960 s | **339 s** | 2.8× |
| Wan 2.2 14B, two 7.2 GB models | 299 s | **257 s** | 14% less time |
| Six model switches in one server | 707 s | **495 s** | 30% less time |
| Flux schnell Q8_0, 8 GB RAM, no swap | ❌ killed by the OOM killer | **65 s** | |
| Flux schnell Q8_0, 8 GB RAM with swap | 609 s | **303 s** | 2× |
| Qwen-Image 20B Q3_K_M, 1328², 8 steps | **193 s** | 225 s | 16% slower |
| HunyuanVideo 1.5 480p, 4 steps | **310 s** | 380 s | 23% slower |
| Flux schnell Q8_0 from a 5400 rpm HDD, cold | **294 s** | 598 s | 2× slower |

The last three rows lose because of the memory-mapped weights: with few steps, re-reading them does not pay off, and from an HDD every step re-reads the part that did not fit in the page cache. The HDD case is fixed in 0.1.1, see [known problems](#known-problems).

Dequantizing one tensor of 25–38 M elements to fp16 on the RTX 3050, median of 30 runs (3 for the numpy ones):

| Type | city96 | GGUF-Next | GGUF-Next + `compile_dequant` |
| --- | --- | --- | --- |
| Q4_K | 4.37 ms | 3.90 ms | 1.10 ms |
| Q6_K | 5.91 ms | 5.21 ms | 2.08 ms |
| IQ4_XS | 6.29 ms | 5.78 ms | 0.60 ms |
| IQ3_XXS | 888 ms (numpy) | 10.5 ms | 3.09 ms |
| IQ2_XXS | 505 ms (numpy) | 14.1 ms | 1.72 ms |
| IQ1_S | 426 ms (numpy) | 11.4 ms | 0.39 ms |

Every kernel of every pack, the compiled ones included, is bit for bit with gguf-py in fp32. `compile_dequant` speeds up the kernels but not a whole Anima step (1.679–1.691 s against 1.690 s), because the step is bound by matmuls. Peak VRAM is the same as city96 (at most 2970 MiB on Anima).

### New models from official templates

Each model was run from its official ComfyUI template, one server per model, cold page cache.

| Model (text encoder) | city96 | leejet | molbal | Nif00 | GGUF-Next |
| --- | --- | --- | --- | --- | --- |
| ERNIE-Image Turbo (Ministral-3 3B) | ❌ | ❌ | ❌ | ❌ | ❌ in 0.1.0, [fixed in 0.1.1](#known-problems) |
| NetaYume Lumina (Gemma 2 2B) | ❌ | ❌ | ❌ | ❌ | ✅ |
| NewBie Exp0.1 (Gemma 3 4B) | ✅ | ✅ | ✅ | ✅ | ✅ |
| HiDream-I1 Fast (Quadruple loader, Llama 3.1 8B) | ✅ | ✅ | ✅ | ✅ | ✅ |
| SD3.5 Medium, SD3.5 Large Turbo (Triple loader) | ✅ | ✅ | ✅ | ✅ | ✅ |
| Chroma1-HD, FLUX.1 dev | ✅ | ✅ | ✅ | ✅ | ✅ |
| FLUX.2 klein 4B (sd.cpp, Qwen3-4B) | ✅ | ✅ | ✅ | ✅ | ✅ |
| FLUX.3 klein (Qwen3-VL-4B) | ❌ | ❌ | ✅ | ❌ | ✅ |
| Krea 2 Turbo (Qwen3-VL) | ❌ | ❌ | ✅ | ✅ | ✅ |
| Ideogram 4 (sd.cpp, Qwen3-VL-8B) | ❌ | ❌ | ✅ | ✅ | ⚠️ needs `--reserve-vram 1` |
| Qwen-Image 2.1 Turbo | ❌ | ❌ | ⚠️ | ✅ | ⚠️ needs `--reserve-vram 1` |
| Qwen-Image 2.1 (sd.cpp) | ❌ | ❌ | ❌ | ❌ | ⚠️ needs `--reserve-vram 1` |
| Qwen-Image Q3_K_M + Lightning | ✅ | ✅ | ✅ | ✅ | ✅ |
| HunyuanVideo 1.5 480p | ✅ | ✅ | ✅ | ✅ | ✅ |

Wherever both ran, GGUF-Next and city96 gave the same image bit for bit. NewBie is the exception: its stock path differs from run to run in every pack.

### Real files from the release

The six files from the release notes, in six packs. leejet is [leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF), Nif00 is [Nif00/ComfyUI-GGUF](https://github.com/Nif00/ComfyUI-GGUF), molbal is [molbal/ComfyUI-GGUF](https://github.com/molbal/ComfyUI-GGUF) at `3ae2b68`, ChrisColeTech is [ChrisColeTech/ComfyUI-GGUF-Loader](https://github.com/ChrisColeTech/ComfyUI-GGUF-Loader) at `109a281`.

| File | city96 | leejet | Nif00 | molbal | ChrisColeTech | GGUF-Next |
| --- | --- | --- | --- | --- | --- | --- |
| Anima turbo Q4_K_M | ✅ | ✅ | ✅ image differs from city96 | ✅ image differs from city96 | ✅ bit-identical to city96 | ✅ bit-identical to city96 |
| LTX-2.5 Distilled Q4_K_M | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ full generation |
| MiniMax H3 Q4_K (sd.cpp, no metadata) | ❌ unknown architecture | ✅ | ❌ unknown architecture | ✅ | ✅ | ✅ full generation |
| Qwen2.5-VL-7B Q4_K_M | ✅ | ✅ bit-identical | ✅ differs slightly | ✅ bit-identical | ✅ bit-identical | ✅ bit-identical |
| Gemma 4 12B Q5_K_M (LTX-2.5 encoder) | ❌ `gemma4` rejected | ❌ `gemma4` rejected | ❌ `KeyError` | ✅ | ❌ I16 not supported | ✅ |
| Qwen3-VL-32B UD-Q2_K_XL (MiniMax H3 encoder) | ❌ `TypeError` | ❌ wrong keys | ✅ 50 s, 3.0 GB VRAM | ✅ 101 s, 2.7 GB VRAM | ❌ wrong layer sizes | ✅ **20 s, 1.8 GB VRAM** |

- molbal and Nif00 differ from city96 on most images. The difference comes from their DynamicVRAM path, not from molbal's Triton backend: with that backend turned off the image is the same. Nif00 matches city96 with `--disable-dynamic-vram`.
- ChrisColeTech needs OpenCV and torchaudio, which neither its `requirements.txt` nor ComfyUI installs, and its `requirements.txt` cannot be satisfied as written. Both were installed by hand for the test.

Only GGUF-Next and molbal load the Gemma 4 encoder of LTX-2.5. In GGUF-Next, LTX-2.5 and MiniMax H3 run end to end from GGUF files only:

<p align="center">
  <img src="docs/ltx25.webp" alt="LTX-2.5 video made from GGUF files" width="720"><br>
  LTX-2.5 Distilled Q4_K_M + Gemma 4 12B Q5_K_M. 1280×704, 97 frames, the two-stage workflow from ComfyUI's LTX-2.5 template. <a href="docs/ltx25.mp4">MP4 with sound</a>
</p>

<p align="center">
  <img src="docs/minimax-h3.webp" alt="MiniMax H3 video made from GGUF files" width="720"><br>
  MiniMax H3 Q4_K + Qwen3-VL-32B UD-Q2_K_XL. 960×544, 73 frames, 20 steps. <a href="docs/minimax-h3.mp4">MP4 with sound</a>
</p>

Both videos were generated by Claude (Anthropic's AI agent) while it tested the pack: one seed each, not picked or edited. They show that the models run, not the best these models can do. The previews are 12 fps and 720 px wide; the MP4 files are the full 24 fps output. On 4 GB VRAM and 15 GB RAM the transformers ran on the GPU: LTX-2.5 took 25 minutes, MiniMax H3 took 18. The text encoders ran on the CPU (`--novram`), because ComfyUI's Gemma 4 encoder does not fit in 4 GB, see [models](docs/en/models.md#text-encoders). Prompt for both: "A red fox walks through a snowy pine forest at sunrise, golden light between the trees, snowflakes drifting in the air, cinematic tracking shot. Snow crunches under its paws, a soft wind moves through the pines."

## Install

You need a working ComfyUI with Python 3.9 or newer. Remove or disable the original ComfyUI-GGUF first: both packs register the same node names, and the one loaded last wins. To disable it, rename its folder to `ComfyUI-GGUF.disabled`. GGUF-Next prints a warning at startup if it finds another copy.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Zrn59/ComfyUI-GGUF-Next
pip install -r ComfyUI-GGUF-Next/requirements.txt
```

That installs the current `main`. Changes are in [CHANGELOG.md](CHANGELOG.md).

`requirements.txt` lists `gguf>=0.13.0`, `sentencepiece` and `protobuf`. Nothing is pinned. `torch`, `numpy` and `transformers` are not listed. A package that is already installed is not upgraded or downgraded. MXFP4, NVFP4 and Q1_0 files need `pip install -U gguf`.

### Windows portable

Run from the folder that holds `run_nvidia_gpu.bat`:

```bat
git clone https://github.com/Zrn59/ComfyUI-GGUF-Next ComfyUI\custom_nodes\ComfyUI-GGUF-Next
.\python_embeded\python.exe -s -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-GGUF-Next\requirements.txt
```

## Usage

The nodes are in the `bootleg` category, as in upstream:

| Node | Replaces |
| --- | --- |
| Unet Loader (GGUF) | Load Diffusion Model |
| Unet Loader (GGUF/Advanced) | the same, plus `dequant_dtype`, `patch_dtype`, `patch_on_device`, `compile_dequant`, `mmap_policy`, `model_dtype`, `dynamic_vram` |
| CLIPLoader (GGUF), Dual/Triple/QuadrupleCLIPLoader (GGUF) | the stock CLIP loaders, for `.gguf` and `.safetensors`, with the same `device` option (default / cpu) |

- Diffusion models go in `models/unet` or `models/diffusion_models`. Text encoders go in `models/text_encoders` or `models/clip`.
- Qwen2.5-VL and Qwen3-VL need their `mmproj-*.gguf` in the same folder. The loader matches it by file name without the quant suffix. A single `mmproj` in the folder is used only if its projector type fits the encoder.
- `compile_dequant` compiles the dequant kernels with `torch.compile`. It needs `triton`. The first steps are slower while it compiles. fp16/bf16 values are rounded differently from the regular path; the compiled path is closer to fp32 on every tensor. On few-step models this changes small details of the image, as ComfyUI's own TorchCompileModel does ([comparison](docs/en/quants.md#compile_dequant)). It works together with the TorchCompileModel node.
- LoRAs work with the stock LoRA loaders.
- A model bigger than free RAM is not copied into RAM. Its weights stay memory-mapped and are read from the file. When ComfyUI detects a slow disk (an HDD), the model is copied if RAM and swap can hold it. The `mmap_policy` option of the advanced loader forces either way: `copy to RAM` (as upstream) or `keep mmap`.
- `model_dtype` sets the dtype of the unquantized weights and of the computation; `default` lets ComfyUI pick it for your GPU.
- `dynamic_vram` (experimental, off by default) hands the GGUF weights to ComfyUI's dynamic VRAM loader (comfy-aimdo), which pages them between disk, RAM and VRAM itself. In our tests the image is bit for bit the same as the regular path, with and without a LoRA and with TorchCompileModel, and Qwen-Image 2.1 Q4_K_M samples about 6% faster on 4 GB. It needs a ComfyUI with dynamic VRAM (not started with `--disable-dynamic-vram`); otherwise the regular path is used. `dequant_dtype` and `patch_dtype` apply to the regular path only.
- Nothing is read from environment variables: every setting is a node option.

Model list, quant types and speed: [docs/en/models.md](docs/en/models.md), [docs/en/quants.md](docs/en/quants.md).

## Known problems

Found by the [benchmark](#benchmark) in v0.1.0.

Fixed in 0.1.1:

- **The Mistral 3 / Ministral-3 text encoder (ERNIE-Image) did not load** on ComfyUI 0.42 and newer: `KeyError: 'default_num_special_tokens'`.
- **From a slow disk, a model bigger than free RAM was 2–3× slower than upstream**, because the weights that did not fit in the page cache were re-read on every step (Flux Q8_0 598 s against 294 s on an HDD). Now, when ComfyUI's `comfy.storage.fast_storage()` reports the disk as slow, the model is copied into RAM and swap as upstream does, if they can hold it. In the benchmark this brought the HDD runs level with upstream. ComfyUI cannot tell the disk type everywhere (on btrfs it reports "unknown"); there, set `mmap_policy` to `copy to RAM` for a model on a slow disk.
- **`test_compile_path` failed on gguf master on RTX 30xx.** F8_E4M3 is a single cast with nothing to fuse, so it is no longer compiled.

Still open:

- **With few steps, a model kept in mmap can be slower** than copying it: Qwen-Image 20B with 8 steps (225 s against 193 s), HunyuanVideo 1.5 with 4 steps (380 s against 310 s). `mmap_policy` = `copy to RAM` copies it, as upstream does.
- **On 4 GB, Ideogram 4 and Qwen-Image 2.1 ran out of VRAM** while dequantizing the first step. Since 0.1.3 the loader tells ComfyUI how much VRAM the largest weight needs while it is dequantized (4 to 13.5 bytes per element, measured per quant type), not just its output. With ComfyUI 0.46.4 this OOM no longer reproduces on Qwen-Image 2.1 Q4_K_M, with or without the change; Ideogram 4 was not re-tested. If it still happens, start ComfyUI with `--reserve-vram 1`.

## What it does not do

- GPT-OSS (the Lens text encoder) and Ming-Image text encoders do not load from any GGUF, in either tensor layout: ComfyUI builds their MoE experts with an op that only its own quantized formats provide. Planned for 0.2. Qwen3.5 and Gemma 4 in llama.cpp layout load since 0.1.2 (checked with Unsloth's Qwen3.5-0.8B, Qwen3.5-9B and gemma-4-E2B GGUFs).
- Large text-encoder token embeddings are dequantized to fp16 on load, as in upstream.
- With a LoRA, a quantized weight is dequantized and patched on every step, as in upstream. This saves VRAM.
- `compile_dequant` is one switch for the whole process.
- A model bigger than RAM is read from disk on every step, so its speed depends on the disk.

More: [docs/en/README.md](docs/en/README.md). Suggestions: [Discussions](https://github.com/Zrn59/ComfyUI-GGUF-Next/discussions).

## Tests

| Check | Result |
| --- | --- |
| pytest: 25 cases for kernels, layers and the loader. CPU and CUDA, with and without `torch.compile`, gguf 0.13.0, 0.17.1, 0.19.0 and master | all pass |
| Every dequant kernel that gguf-py 0.19 has a reference for (24 types), synthetic data, fp32 output, CPU and CUDA. Q1_0 and Q8_K have their own tests | bit for bit |
| Anima image against city96: Unet Loader (GGUF), the Advanced loader, with a LoRA, both mmap behaviours (`mmap_policy`, the `GGUF_RELEASE_MMAP` variable before 0.1.3) | bit-identical |
| Qwen2.5-VL-7B text encoding against city96 and leejet | bit-identical |
| `compile_dequant` on every quantized tensor of the Anima file | never further from fp32 than the regular path |
| Benchmark: 2481 jobs, 22 diffusion models, 10 text-encoder families, 10 other packs | [results above](#benchmark), raw data on [GitHub](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark) and [Hugging Face](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark) |
| LTX-2.5 and MiniMax H3 text-to-video with sound, GGUF files only | videos above |
| `pip install -r requirements.txt` in a ComfyUI venv | adds only `gguf` and `protobuf`, `pip check` is clean |

CI runs the pytest suite on every push. How to run it and the full list of checks: [docs/en/testing.md](docs/en/testing.md). Every change is listed in [CHANGELOG.md](CHANGELOG.md).

## Authors

- **[Zrn59](https://github.com/Zrn59)**, lead developer. Started the fork and decided what it had to do: which models, quant types and text encoders to support, which packs to compare against, what counts as done. Wrote code together with Claude, tested the changes on real models and found most of the bugs fixed here, reviewed every result and decided what went into the release. For the benchmark, set what to test (models, packs, scenarios), corrected how it was measured, and decided which runs to add next.
- **Claude** (Opus 5.5, Anthropic's AI agent, in Claude Code), co-developer. Wrote code together with Zrn59: the dequant kernels, the loader and layer changes, the tests and the docs. Ran the first comparisons with the other packs and generated the example videos. In a separate session, wrote the benchmark harness and ran the benchmark for three days, watching the jobs, logs and results.

Commits are authored by Zrn59, with Claude as co-author.

## License

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- Original project: © [city96](https://github.com/city96/ComfyUI-GGUF) and the ComfyUI-GGUF contributors.
- The Qwen3-VL mmproj mapping, the Ideogram4, Krea2, MiniMax and Qwen-Image 2.1 fingerprints and the Qwen3.5 llama.cpp key mapping and corrections come from [leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF).
- Reading the ConvRot GGUF formats (Q8_CR, Q4_CR, Q4_CR_L, Q1_CR_XL), the Gemma 4 llama.cpp key map, the raw-byte tokenizer keys and the Qwen3-VL text-only placeholders follow [molbal/ComfyUI-GGUF](https://github.com/molbal/ComfyUI-GGUF) (Apache-2.0).
- Rebuilding the Gemma 4 tokenizer from GGUF metadata follows [Nif00/ComfyUI-GGUF](https://github.com/Nif00/ComfyUI-GGUF) (Apache-2.0).
- The ConvRot Hadamard rotation matches [comfy_kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Comfy-Org, Apache-2.0).
- The dequant kernels are ports of the gguf-py / ggml reference code from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
