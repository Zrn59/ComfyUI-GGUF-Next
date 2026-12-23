# ComfyUI-GGUF-Next

<div align="center">

**English** · [Русский](README.ru.md) · [Docs](docs/en/README.md) · [Документация](docs/README.md)

</div>

**GGUF models in ComfyUI: about half the size of an INT8 file, at INT8 speed.**

GGUF loader nodes for ComfyUI. A regular GGUF file (Q4_K_M, Q8_0, any quant) stays packed in memory, and its layers multiply in INT8 straight from it. No conversion, no special file, nothing to switch on.

| RTX 3050 Laptop (4 GB), s/step | GGUF Q4_K_M in float, as in 0.2 | **GGUF Q4_K_M, now** | ComfyUI's INT8 ConvRot file |
| --- | --- | --- | --- |
| Anima 1024², cfg 4.5 | 2.84 | **1.53** | 1.58 |
| Anima 2048² with a LoRA, cfg 4.5 | 18.2 | **14.1** | 14.8 |
| Qwen-Image 2.1 1024², cfg 1, doesn't fit in VRAM | 4.96 | **2.4** | 2.2–2.7 |
| File size, Anima / Qwen-Image 2.1 | 1.4 / 4.2 GB | **1.4 / 4.2 GB** | 2.7 / 7.3 GB |

ComfyUI 0.46.4, 2–4 runs each. A Q4 file holds less of the original model than an INT8 one: this is about size at the same speed, not about better images. In float, or with INT8, the same GGUF file gives slightly different images ([how much](docs/en/models.md#gguf-backend-options-and-gguf-inspect-02)).

- **NVIDIA RTX 20xx and newer**: INT8, also without Triton (Windows), then about 1.6× instead of 1.9× faster than float. Measured on one RTX 3050 so far, not on Windows. Reports from other cards are welcome in [Discussions](https://github.com/Zrn59/ComfyUI-GGUF-Next/discussions).
- **CPUs with AVX-512 VNNI or AMX**: INT8 too. Anima 512² on a Core i5-11400H: 11.1 → 6.2 s/step after a slower first step.
- **AMD RX 7000 and 9000 on ROCm**: INT8 if it proves faster on your card, which RX 9000 should. Written without an AMD GPU at hand: please report.
- **Macs**: dequantization in Metal, several times faster than before (measured on an M4). INT8 with torch 2.16 or newer if it proves faster on your chip, which only the M5 is likely to: please report.
- **Other GPUs and older CPUs**: float, as in 0.2.

> **This is on `main` (nightly), not in a release yet.** ComfyUI-Manager installs 0.2.1 unless you pick nightly. For the images of 0.2, set `compute` to `float` in GGUF Backend Options.

<div align="center">

[![zrn59.me](https://img.shields.io/badge/⚡_Powered_by-zrn59.me-f59e0b?style=for-the-badge&labelColor=18181b)](https://zrn59.me)
[![Donate](https://img.shields.io/badge/☕_Support_/_Donate-ff5f57?style=for-the-badge&labelColor=18181b)](https://www.donationalerts.com/r/zrn59)

*Custom Bot & Web Development • Data Parsing • Isolated Docker Hosting — **[zrn59.me](https://zrn59.me)***

</div>

---


> **0.1.3 stays available**: pick it in ComfyUI-Manager's version list, or take the [v0.1.3 release](https://github.com/Zrn59/ComfyUI-GGUF-Next/releases/tag/v0.1.3) (`git checkout v0.1.3` in a clone). To reproduce an image made with 0.1.3, use the GGUF Legacy Processing node.  
> The [benchmark repo](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark) contains results for v0.1.0 (Nov 2026); 0.2's measurements against 0.1.3 are below.

This is a fork of [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) with more quant types, more diffusion models and more text encoders. Node IDs, inputs and the category are the same, so existing workflows open unchanged. All 35 ggml storage types, 26 of them quantized, are handled in torch, on the GPU.

**0.2** rebuilt everything behind those six nodes ([architecture](docs/en/architecture.md)). Images stay bit for bit those of 0.1.3, except for four fixes [listed below](#same-images-as-013), and the GGUF Legacy Processing node brings even those back.

## What's new in 0.2

Measured on an RTX 3050 Laptop (4 GB) with 15 GB of RAM, ComfyUI 0.46.4, against 0.1.3 on the same machine: medians of 3 or more rounds, the two versions alternating. Every image and conditioning in these runs was bit for bit 0.1.3's, and so was every video on the default classic path. Two exceptions: on a 4 GB GPU the LTX-2.5 latent with `dynamic_vram` is not the classic path's (relative L2 difference 0.39), one reason the option is off by default, and Gemma 4 12B, which 0.1.3 can't run on a 4 GB GPU, can't be compared: its conditioning on the GPU is 2.5·10⁻³ away from what 0.1.0 gave on the GPU.

| | 0.1.3 | 0.2 |
| --- | --- | --- |
| Anima Q4_K_M, s/step at 512² / 1024² | 0.612 / 1.688 | **0.383 / 1.450** |
| the same with its turbo LoRA, 512² / 1024² | 0.914 / 1.991 | **0.571 / 1.655** |
| Qwen-Image 2.1 Q4_K_M at 512², s/step | 2.35 | **1.58** |
| Qwen3-VL-8B / Qwen3.5-9B text encoder: load + first prompt | 13.4 s / 21.0 s | **6.2 s / 9.5 s** |
| Gemma 4 E2B text encoder: file to state dict, cold | 41.4 s | **2.2 s** (with its vision tower, new in 0.2) |
| RAM after switching between Anima and Qwen-Image 2.1 | 4.0–5.6 GiB | **2.9 GiB** |
| Unloading a memory-mapped model with 2.3 GB on the GPU | 2.1 GiB of new RAM, 0.82 s | **nothing, 0.07 s** |
| LTX-2.5 Q4_K_M (14.6 GiB, larger than RAM) with `dynamic_vram`, s/step, first / second job | 13.7 / 18.3 | **8.0 / 9.5** |

- **Faster dequantization** on NVIDIA GPUs: every quant type's kernel is compiled into one fused kernel that gives the same bits, 1.3–29× faster per type. The first steps of a session compile them (0.4–3 s per type; later sessions use inductor's disk cache).
- **LoRAs** cost a third less per step, with the same bits (Anima's turbo LoRA: 0.30 → 0.19–0.21 s per step).
- **Text encoders load 4.5–20× faster** from the file: the pack reads GGUF files with its own reader instead of gguf-py's.
- **Fewer out-of-memory errors on 4 GB**: Qwen-Image 2.1 Turbo Q4_K_M at 1024² runs its second job of a session (the sd.cpp Q4_0 file still needs `--reserve-vram 1`), which ran out of VRAM in 0.1.3, and Gemma 4 12B (LTX-2.5's text encoder) encodes on the GPU.
- **Saving and merging GGUF models work** (ModelSave, CheckpointSave, CLIPSave, the merge nodes); in 0.1.3 they failed.
- **New text encoders**: GPT-OSS (Lens) from llama.cpp's GGUFs, Ming-Image from GGUFs with ComfyUI tensor names, and image input for Qwen3.5 and Gemma 4 through their `mmproj` files.
- **`dynamic_vram` reads GGUF weights straight from the file**, as ComfyUI does for safetensors, instead of copying them out of the memory map.
- **Three new nodes**: GGUF Legacy Processing (v0.1.3), GGUF Backend Options (processing options: precise dequantization, LoRAs as a side path, a VRAM reserve for the LoRA math) and GGUF Inspect (a report on a loaded model).
- **Tools**: `convert.py` holds one tensor at a time (a 4.2 GB model: 0.4 GB of RAM instead of 4.4 GB, 21 s → 7.5 s, the same output), Wan and HunyuanVideo need no `fix_5d_tensors.py` step any more, and the llama.cpp patch is generated from the pack's architecture list.

Everything else, with its numbers: [CHANGELOG.md](CHANGELOG.md).

### Same images as 0.1.3

<p align="center">
  <img src="docs/screenshot-identical.png" alt="Anima generated with city96/ComfyUI-GGUF and with GGUF-Next" width="720"><br>
  Anima Q4_K_M, same workflow and seed. Left: city96/ComfyUI-GGUF. Middle: GGUF-Next. Right: the difference, 0 values differ.
</p>

This section is about 0.2 (and about `main` with `compute` = `float`).

On the defaults of the six nodes, 0.2 gives 0.1.3's results bit for bit. Two automated comparisons check this against 0.1.3 extracted from git: every kernel, state dict, layer, LoRA type and node output, and 15 whole generations with the memory decisions that can change an image ([testing](docs/en/testing.md#comparison-with-013)). Four things differ on purpose, because 0.1.3 did them wrong:

- the Advanced loader's `dequant_dtype` and `patch_dtype` belong to the model it loads; in 0.1.3 the last loader that ran set them for every GGUF model and text encoder;
- so does `compile_dequant`, which in 0.1.3 was one switch for the whole process;
- `compile_dequant` dequantizes in float32 with one rounding; 0.1.3's compiled path rounded otherwise;
- hook (scheduled) LoRAs reach quantized weights; 0.1.3 skipped them silently.

The console says when one of these makes a model compute differently from 0.1.3. **GGUF Legacy Processing (v0.1.3)** takes a model and/or a text encoder and runs it exactly as 0.1.3 did, bit for bit: use it to reproduce an image made with 0.1.3.

### Compared with city96/ComfyUI-GGUF

| | city96/ComfyUI-GGUF | ComfyUI-GGUF-Next 0.2 |
| --- | --- | --- |
| Storage types handled in torch | 15, of them 12 quantized | 35 (all ggml storage types), of them 26 quantized |
| IQ1/IQ2/IQ3, TQ (Unsloth "UD" files) | numpy on the CPU, every layer, every step | torch, bit-exact with gguf-py |
| Dequantization on NVIDIA GPUs | eager torch | one compiled kernel per weight, same bits, 1.3–29× faster than 0.1.3 |
| Multiplication | bf16 / fp16 | on `main`: INT8 where the hardware is fast at it |
| Weights that don't fit in VRAM | copied while the GPU waits | on `main`: copied while the layer before computes (NVIDIA) |
| Diffusion architectures | whitelist of 12 | whatever your ComfyUI detects |
| Text encoders | T5, Llama, Qwen2.5-VL, Qwen3, Gemma 3 | + Gemma 2, Gemma 4, Qwen2, Qwen3-VL incl. 32B, Qwen3.5, Mistral 3, GPT-OSS, Ming-Image, ComfyUI-layout GGUFs |
| Quantized `scale_shift_table`, `modulation` | raw blocks copied into the weight | dequantized on load |
| Conv1d, Conv3d, ConvTranspose, RMSNorm | not quantized | quantized |
| Embedding lookup | whole table dequantized per call | only the looked-up rows |
| Model bigger than free RAM | copied into RAM on first load, ends up in swap | stays memory-mapped, read from the file; copied when ComfyUI detects a slow disk |
| Saving or merging a GGUF model | fails | works |
| Hook (scheduled) LoRAs on quantized weights | skipped | applied |
| `convert.py` / `lcpp.patch` architectures | 11 | 30 |

On regular quants the output is the same as upstream, bit for bit, and 0.2 keeps it. In the [benchmark](#benchmark-against-other-packs-v010) below that held in 268 of 269 pairs (the one other pair did not repeat on a rerun) and 91 of 91 in a second round, on 5 architectures, 2 versions of torch and of ComfyUI, 6 sets of launch flags, with LoRA and on the CPU. IQ1/IQ2/IQ3 files are the exception: they differ from upstream in the last bit, PSNR 20–40 dB, and neither is closer to the original. CLIPLoader (GGUF) gives the same image as the stock CLIPLoader.

## Benchmark against other packs (v0.1.0)

This benchmark ran GGUF-Next v0.1.0 in November 2026; 0.2's changes against 0.1.3 are [above](#whats-new-in-02).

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

You need ComfyUI v0.3.68 or newer, with Python 3.9 or newer (CI tests 3.10 and 3.12). Remove or disable the original ComfyUI-GGUF first: both packs register the same node names, and the one loaded last wins. To disable it, rename its folder to `ComfyUI-GGUF.disabled`. GGUF-Next prints a warning at startup if it finds another copy.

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

| Node | What it is |
| --- | --- |
| Unet Loader (GGUF) | Load Diffusion Model for GGUF files |
| Unet Loader (GGUF/Advanced) | the same, plus `dequant_dtype`, `patch_dtype`, `patch_on_device`, `compile_dequant`, `mmap_policy`, `model_dtype`, `dynamic_vram` |
| CLIPLoader (GGUF), Dual/Triple/QuadrupleCLIPLoader (GGUF) | the stock CLIP loaders, for `.gguf` and `.safetensors`, with the same `device` option (default / cpu) |
| GGUF Legacy Processing (v0.1.3) | new in 0.2: a model and/or text encoder passed through it computes exactly as with 0.1.3 |
| GGUF Backend Options | new in 0.2: how a GGUF model or text encoder computes: `precise_dequant`, `lora_mode` (exact / bypass), `lora_vram_reserve`, and on `main` `compute` (auto / int8 / float) ([details](docs/en/models.md#gguf-backend-options-and-gguf-inspect-02)) |
| GGUF Inspect | new in 0.2: a text report on a model or text encoder (quant types, options in effect, kernels, LoRAs, placement); connect its output to Preview Any |

- Diffusion models go in `models/unet` or `models/diffusion_models`. Text encoders go in `models/text_encoders` or `models/clip`.
- Qwen2.5-VL, Qwen3-VL, Qwen3.5 and Gemma 4 take their `mmproj-*.gguf` from the same folder (image input for Qwen3.5 and Gemma 4 is new in 0.2). The loader matches it by file name without the quant suffix. A single `mmproj` in the folder is used only if its projector type and width fit the encoder.
- `compile_dequant` dequantizes the model in float32 and rounds once, the closest an fp16 or bf16 value can be to the float32 result: one compiled kernel per weight on NVIDIA GPUs (needs `triton`), the regular kernels in float32 on the CPU. Since 0.2 it applies to the model that loader loads. Images differ from those of 0.1.3's `compile_dequant` in small details ([comparison](docs/en/quants.md#compile_dequant)); GGUF Legacy Processing brings 0.1.3's back. It works together with the TorchCompileModel node.
- LoRAs work with the stock LoRA loaders and, since 0.2, with the hook (scheduled) LoRA nodes on quantized weights too. In INT8 (on `main`) a plain LoRA runs beside the layer and arrives whole. In float a LoRA is by default applied after dequantization on every step, as upstream does. That loses part of a LoRA whose change is smaller than bf16 can resolve: of Anima's turbo LoRA, 71% arrives in the median layer. GGUF Backend Options' `lora_mode` bypass (also faster at image sizes) and `precise_dequant` keep all of it.
- Saving (ModelSave, CheckpointSave, CLIPSave) and merging work with GGUF models since 0.2. A GGUF weight is saved as the model computes with it, dequantized and with its LoRA applied, in an ordinary safetensors checkpoint.
- A model bigger than free RAM is not copied into RAM. Its weights stay memory-mapped and are read from the file; since 0.2, unloading it costs no RAM. When ComfyUI detects a slow disk (an HDD), the model is copied if RAM and swap can hold it. The `mmap_policy` option of the advanced loader forces either way: `copy to RAM` (as upstream) or `keep mmap`.
- `model_dtype` sets the dtype of the unquantized weights and of the computation; `default` lets ComfyUI pick it for your GPU.
- `dynamic_vram` (off by default) hands the GGUF weights to ComfyUI's dynamic VRAM loader (comfy-aimdo), which pages them between disk, RAM and VRAM itself; since 0.2 it reads them straight from the file. That pays off on models about as large as RAM: LTX-2.5 Q4_K_M (14.6 GiB on 15 GiB of RAM) samples at 8.0–9.5 s/step, against 13.7–18.3 with 0.1.3's version of this path and 12.6–70 on the regular path. Images are the regular path's whenever ComfyUI batches the same way; under VRAM pressure it can run cond and uncond together where the regular path does not, and then the whole image changes. That is why it stays off by default. It needs a ComfyUI with dynamic VRAM (not started with `--disable-dynamic-vram`), and v0.18 or newer to read from the file. `dequant_dtype`, `patch_dtype` and GGUF Backend Options apply to the regular path only.
- Nothing is read from environment variables: every setting is a node option.

Model list, quant types and speed: [docs/en/models.md](docs/en/models.md), [docs/en/quants.md](docs/en/quants.md). How it works and what it stays compatible with: [docs/en/architecture.md](docs/en/architecture.md).

## Known problems

Fixed in 0.2, measured against 0.1.3 with 4 GB of VRAM and 15 GB of RAM:

- **Qwen-Image 2.1 at 1024² ran out of VRAM** in the second job of a session, and with the viggle LoRA r256 lost the LoRA on 6–7 layers in every run. Now every job runs with the Turbo Q4_K_M file; the sd.cpp Q4_0 file still needs `--reserve-vram 1`. On a nearly full card ComfyUI can still run out of memory in a LoRA's math and leave that layer without it (here: 4 layers in 1 of 3 runs). GGUF Backend Options' `lora_vram_reserve` keeps VRAM free for that math, and `lora_mode` bypass doesn't need it.
- **Gemma 4 12B, LTX-2.5's text encoder, ran out of VRAM on a 4 GB GPU.** It encodes there now (104 s for the load and the first prompt).
- **RAM grew with every switch between models** (Anima and Qwen-Image 2.1: 4.0–5.6 GiB after the Anima jobs). Now 2.9 GiB every time.
- **Saving or merging a GGUF model failed**, **hook (scheduled) LoRAs skipped quantized weights**, and **`dequant_dtype` set on one Advanced loader changed other GGUF models**. All three work as expected now; GGUF Legacy Processing brings back 0.1.3's results where they differ.
- **`tools/fix_5d_tensors.py` failed with NumPy 2.5 or newer.** Fixed, and files converted with 0.2's `convert.py` don't need it.

Fixed in 0.1.1, found by the [benchmark](#benchmark-against-other-packs-v010) in v0.1.0:

- **The Mistral 3 / Ministral-3 text encoder (ERNIE-Image) did not load** on ComfyUI 0.42 and newer: `KeyError: 'default_num_special_tokens'`.
- **From a slow disk, a model bigger than free RAM was 2–3× slower than upstream**, because the weights that did not fit in the page cache were re-read on every step (Flux Q8_0 598 s against 294 s on an HDD). Now, when ComfyUI's `comfy.storage.fast_storage()` reports the disk as slow, the model is copied into RAM and swap as upstream does, if they can hold it. In the benchmark this brought the HDD runs level with upstream. ComfyUI cannot tell the disk type everywhere (on btrfs it reports "unknown"); there, set `mmap_policy` to `copy to RAM` for a model on a slow disk.
- **`test_compile_path` failed on gguf master on RTX 30xx.** F8_E4M3 is a single cast with nothing to fuse, so it is no longer compiled.

Fixed on `main`, after 0.2.1:

- **One out-of-memory error turned a type's fast dequantization kernel off for the rest of the session** and fell back to one that needs more memory. The kernel is now tried again with torch's cache emptied and stays in use.
- **A LoRA whose math didn't fit in VRAM was skipped for that layer** while the job reported success. It is now applied in pieces.

Still open:

- **With few steps, a model kept in mmap can be slower** than copying it: Qwen-Image 20B with 8 steps (225 s against 193 s), HunyuanVideo 1.5 with 4 steps (380 s against 310 s), measured with v0.1.0. `mmap_policy` = `copy to RAM` copies it, as upstream does.
- **The first steps of a session are slower**: they compile the dequantization kernels for the model's quant types, 0.4–3 s per type. Later sessions take them from inductor's disk cache.
- **A model larger than RAM on the regular path** stays slow in its second job of a session (LTX-2.5: 25–70 s/step, as in 0.1.3). `dynamic_vram` runs it at 9.5 s/step.
- **Ideogram 4 on 4 GB** ran out of VRAM in v0.1.0 and was not re-tested since. If it still happens, start ComfyUI with `--reserve-vram 1`.
- **Windows**: CI runs the tests there on the CPU; nothing was measured on Windows, and INT8 on a Windows GPU wasn't tried.
- **AMD GPUs and M5 Macs**: INT8 compute there has never run on the hardware itself (the Mac kernels pass their tests on a virtual M1). Each kernel is checked on the device before it is used, and INT8 is used only if it measures faster.

## What it does not do

- Large text-encoder token embeddings (64k rows or more) are dequantized to fp16 on load, as in upstream. Since 0.2 this happens a few thousand rows at a time, so Gemma 4 12B's table needs 2.0 GB of RAM instead of 6.9 GB.
- In float, by default, a quantized weight with a LoRA is dequantized and patched on every step, as in upstream. This saves VRAM.
- Gemma 4's audio tower, in its `mmproj` file, is not loaded.
- Ming-Image's text encoder loads only from GGUFs with ComfyUI tensor names; llama.cpp doesn't convert it.
- On the `dynamic_vram` path `compile_dequant` is still one switch for the whole process, as in 0.1.3, and GGUF Backend Options don't apply.
- A model bigger than RAM is read from disk on every step, so its speed depends on the disk.

More: [docs/en/README.md](docs/en/README.md). Suggestions: [Discussions](https://github.com/Zrn59/ComfyUI-GGUF-Next/discussions).

## Tests

| Check | Result |
| --- | --- |
| pytest, 344 tests: kernels, the reader, layers, the loader, every released interface, other packs' calls, the ComfyUI contract, the comparison with 0.1.3, the new nodes, the tools. CPU and CUDA, with and without `torch.compile` | all pass |
| CI on every push: gguf 0.13.0, the latest release and llama.cpp master; ComfyUI v0.3.68, v0.46.4 and master; Windows on the CPU | |
| `bench/compare.py` against 0.1.3: every kernel on every quant type with special values, the state dicts of 29 synthetic and 12 real files, layers, 24 LoRA runs over every adapter type, `torch.compile`, hook LoRAs, merging, saving, every node option | identical, apart from the documented changes |
| `bench/e2e.py`: 15 whole generations in 4 configurations, with the memory decisions | 14 identical, 1 the documented `compile_dequant` change |
| `bench/run.py`: speed and memory against 0.1.3, alternating rounds, bootstrap intervals | [numbers above](#whats-new-in-02) |
| Every dequant kernel that gguf-py has a reference for, fp32 output, CPU and CUDA | bit for bit |
| Anima images and Qwen2.5-VL-7B text encoding against city96 (checked with 0.1.x, whose results 0.2 keeps) | bit-identical |
| Benchmark against other packs (v0.1.0): 2481 jobs, 22 diffusion models, 10 text-encoder families, 10 other packs | [results above](#benchmark-against-other-packs-v010), raw data on [GitHub](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark) and [Hugging Face](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark) |
| LTX-2.5 and MiniMax H3 text-to-video with sound, GGUF files only | videos above |
| `pip install -r requirements.txt` in a ComfyUI venv | adds only `gguf` and `protobuf`, `pip check` is clean |

How to run the tests and the full list of checks: [docs/en/testing.md](docs/en/testing.md). Every change is listed in [CHANGELOG.md](CHANGELOG.md).

## Authors

- **[Zrn59](https://github.com/Zrn59)**, lead developer. Started the fork and decided what it had to do: which models, quant types and text encoders to support, which packs to compare against, what counts as done. Wrote code together with Claude, tested the changes on real models and found most of the bugs fixed here, reviewed every result and decided what went into the release. For the benchmark, set what to test (models, packs, scenarios), corrected how it was measured, and decided which runs to add next.
- **Claude** (Opus 5.5, Anthropic's AI agent, in Claude Code), co-developer. Wrote code together with Zrn59: the dequant kernels, the loader and layer changes, the tests and the docs. Ran the first comparisons with the other packs and generated the example videos. In a separate session, wrote the benchmark harness and ran the benchmark for three days, watching the jobs, logs and results.

For 0.2, Zrn59 set the goals of the redesign, decided the questions its plan left open (which 0.1.3 behaviours to fix and how to keep them reachable, how to benchmark, which ComfyUI versions to support) and started each milestone. Claude wrote the plan, the code, the tests and the benchmarks, one milestone at a time.

Commits are authored by Zrn59, with Claude as co-author, apart from those merged from contributors' pull requests.

### Contributors

- **[cynodesmus](https://github.com/cynodesmus)**, who helped the project grow from its first weeks. Suggested `--tensor-type` overrides for image models in `lcpp.patch` ([Discussion #1](https://github.com/Zrn59/ComfyUI-GGUF-Next/discussions/1), done in 0.1.3), reported the Qwen-Image-Edit-2511 conversion problems and the low-RAM case for `convert.py` ([Discussion #2](https://github.com/Zrn59/ComfyUI-GGUF-Next/discussions/2)), and fixed them in [PR #4](https://github.com/Zrn59/ComfyUI-GGUF-Next/pull/4) (0.2.1), together with the llama.cpp v1.1.0 build of the patch.

## License

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- Original project: © [city96](https://github.com/city96/ComfyUI-GGUF) and the ComfyUI-GGUF contributors.
- The Qwen3-VL mmproj mapping, the Ideogram4, Krea2, MiniMax and Qwen-Image 2.1 fingerprints and the Qwen3.5 llama.cpp key mapping and corrections come from [leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF).
- Reading the ConvRot GGUF formats (Q8_CR, Q4_CR, Q4_CR_L, Q1_CR_XL), the Gemma 4 llama.cpp key map, the raw-byte tokenizer keys and the Qwen3-VL text-only placeholders follow [molbal/ComfyUI-GGUF](https://github.com/molbal/ComfyUI-GGUF) (Apache-2.0).
- Rebuilding the Gemma 4 tokenizer from GGUF metadata follows [Nif00/ComfyUI-GGUF](https://github.com/Nif00/ComfyUI-GGUF) (Apache-2.0).
- The GPT-OSS pre-tokenizer pattern and the Gemma 4 vision tower's tensor names follow [llama.cpp](https://github.com/ggml-org/llama.cpp) and its gguf-py (MIT).
- The ConvRot Hadamard rotation matches [comfy_kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Comfy-Org, Apache-2.0); `compute` int8 multiplies with its `int8_linear`.
- The dequant kernels are ports of the gguf-py / ggml reference code from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
