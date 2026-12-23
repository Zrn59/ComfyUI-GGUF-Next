# Architecture (0.2)

**English** · [Русский](../architecture.md)

How ComfyUI-GGUF-Next 0.2 is built, what it promises to stay compatible with, and where its results may differ from 0.1.3's. For using the nodes, see the [README](../../README.md); for models and quant types, [models.md](models.md) and [quants.md](quants.md); for tests and benchmarks, [testing.md](testing.md). The design and every measurement behind it are in [PLAN.md](../../PLAN.md).

0.2 is a redesign behind the same six nodes. The 0.1.3 code was correct but had grown by accretion. 0.2 replaced it milestone by milestone and checked every step against 0.1.3 with automated comparators and benchmarks.

## Compatibility policy

### The interface

- **The six nodes are frozen**: Unet Loader (GGUF), Unet Loader (GGUF/Advanced), CLIPLoader (GGUF), and the Dual, Triple and Quadruple CLIP loaders. Their ids, display names, category, outputs, inputs (order, types, options, defaults) and function parameters stay as they are, so workflows saved with city96's pack or any earlier GGUF-Next open unchanged. `tests/test_interface.py` checks this against the snapshots of every released interface: city96 at the fork point and GGUF-Next 0.1.0 to 0.1.3. It also checks that saved widget values land on the same inputs, as the ComfyUI frontend restores them.
- **New behaviour comes in new nodes**. 0.2 adds three: GGUF Legacy Processing (v0.1.3), GGUF Backend Options and GGUF Inspect. Nothing was added to the six nodes.
- **The Python API other packs use stays**: the root modules `nodes`, `ops`, `loader` and `dequant`, with the symbols, signatures and attributes ComfyUI-MultiGPU, ComfyUI-KJNodes, ComfyUI-Trellis2-GGUF, WanVideoWrapper and the image metadata extension rely on. They find the pack when it sits in a folder named `ComfyUI-GGUF`. `tests/test_facades.py` installs the pack under that name and makes their calls.

### Results

On the six nodes' defaults, 0.2 gives 0.1.3's results bit for bit (since then with E6 below as the exception for diffusion models): images, video, conditionings, and the memory decisions that can change them. Those decisions are how much of a model ComfyUI loads and whether it runs cond and uncond in one batch. One model can't be compared: 0.1.3 can't run Gemma 4 12B on a 4 GB GPU, and 0.2's conditioning there is 2.5·10⁻³ away from what 0.1.0 gave on the GPU. Two comparators check this against 0.1.3 extracted from git:

- `bench/compare.py` compares every dequantization kernel on every quant type with ordinary and special values, the state dicts of 29 synthetic files and all local model files, layer outputs, 24 LoRA runs over every adapter type, `torch.compile`, hook LoRAs, merging, saving, and what each node hands to ComfyUI.
- `bench/e2e.py` runs whole generations in a throwaway ComfyUI server per side, 15 jobs in 4 configurations, and compares the latents and the memory decisions.

Where 0.2's default differs on purpose, the difference is an **exception**. Each one fixes something 0.1.3 did wrong, and **GGUF Legacy Processing (v0.1.3)** undoes all of them: models and text encoders passed through it compute as with 0.1.3, bit for bit.

| | In 0.1.3 | In 0.2 |
| --- | --- | --- |
| E1 | `dequant_dtype` and `patch_dtype` of an Advanced loader were class attributes: the last loader that ran set them for every GGUF model and text encoder in the process | they belong to the model the loader loads |
| E2 | `compile_dequant` was one switch for the whole process | it belongs to the model the loader loads |
| E3 | hook (scheduled) LoRAs skipped quantized weights: ComfyUI logged an error and ran the layer without the LoRA | they reach quantized weights |
| E5 | `compile_dequant` used inductor's own roundings | it dequantizes in float32 and rounds once |
| E6 (after 0.2.1) | diffusion models multiplied in bf16 / fp16 | their large Linear layers multiply in INT8 where that is faster. `compute` = `float` in GGUF Backend Options brings 0.2's images back, bit for bit |

The console says once per model when a setting makes it compute differently from 0.1.3, and names the node. E4 was planned (new kernels under TorchCompileModel) and not taken: a compiled graph keeps 0.1.3's operations, because inductor fuses them as fast as the new kernels (PLAN.md, decision D10). TorchCompileModel gives 0.1.3's results.

Two things change results only when you ask for them:

- **GGUF Backend Options**: `precise_dequant`, `lora_mode` bypass, `lora_vram_reserve` ([models.md](models.md#gguf-backend-options-and-gguf-inspect-02));
- **`dynamic_vram`** on the Advanced loader: ComfyUI's dynamic VRAM loader. It is bit for bit the classic path whenever ComfyUI batches the same way, which it doesn't always under VRAM pressure (PLAN.md, D11). That is why the classic path stays the default.

### Supported versions

| | |
| --- | --- |
| ComfyUI | v0.3.68 and newer. CI tests v0.3.68, v0.46.4 and master (weekly). Older versions fail: the pack's `cast_bias_weight` wrapper needs the `offloadable` parameter that v0.3.68 added. Newer features are detected and used where present: comfy_kitchen (v0.8), comfy-aimdo's dynamic VRAM (v0.12, on by default since v0.16), file slices, which let it read GGUF weights from the file (v0.18) |
| gguf-py | 0.13.0 and newer (CI: 0.13.0, the latest release, llama.cpp master). The runtime carries its own copy of ggml's type table and IQ tables, so it loads types the installed gguf-py doesn't know (MXFP4, NVFP4 and Q1_0 with gguf-py 0.13); gguf-py is still used by the tools and the tests |
| Python | 3.9 or newer per `pyproject.toml`; CI runs 3.10 and 3.12 |
| GPU | NVIDIA with Triton for the compiled kernels (measured on an RTX 3050 Laptop with 4 GB). Without Triton, and on the CPU, MPS, XPU and DirectML, the 0.1.3 kernels run, with the same results. ROCm goes through the same self-check as CUDA, untested |
| OS | Linux, measured. Windows: a CI job on the CPU; nothing was measured on Windows |

`tests/test_comfy_contract.py` lists every ComfyUI function, class and attribute the pack calls or overrides, with the parameter positions it relies on, so a change in ComfyUI fails there by name instead of deep inside a model load.

## Layout

| Path | What it holds |
| --- | --- |
| `__init__.py` | registers the nodes |
| `nodes.py`, `ops.py`, `loader.py`, `dequant.py`, `memory.py`, `dynamic.py` | the six nodes, the GGUF patcher and layers, the loader, the 0.1.3 kernels (the reference), RAM and VRAM decisions, the dynamic VRAM layout. Their public names are the API other packs use |
| `nodes_extra.py` | the three 0.2 nodes |
| `gguf_next/format/` | the GGUF reader, ggml's type table, the IQ lookup tables |
| `gguf_next/arch/` | the architecture registry: diffusion fingerprints (`diffusion.py`), text-encoder families (`text.py`), the llama.cpp side (`lcpp.py`) |
| `gguf_next/kernels/` | the compiled exact dequantization, the fused LoRA tail, the self-check gate and tracing rule |
| `gguf_next/classic/`, `gguf_next/dynamic/`, `gguf_next/mappings.py` | the RAM side of the classic path; file slices for dynamic VRAM; which tensors view a GGUF file |
| `gguf_next/options.py` | per-model options |
| `tools/` | `convert.py`, the llama.cpp patch and its generator, `fix_5d_tensors.py` |
| `bench/`, `tests/` | comparators, benchmarks, tests ([testing.md](testing.md)) |

Nothing in `gguf_next/` imports the root modules; most of it doesn't import ComfyUI either.

## From file to state dict

- **Reader** (`gguf_next/format/reader.py`). One open per file. The header is parsed in Python, and metadata arrays (a tokenizer's 150k–260k strings) are decoded only when asked for. Tensors are read-only views of one memory map, so nothing is copied. It handles split files and tensors with more than 4 dimensions. Damaged files, big-endian files and GGUF version 1 are refused with an error that says why. A llama.cpp text encoder's header takes 40–110 ms to read, where gguf-py's reader took 7–18 s.
- **Diffusion models** keep their tensor names; ComfyUI detects the model from them. The fingerprints in `gguf_next/arch/diffusion.py` only name the architecture when a file has none, and `tools/convert.py` writes the name from them.
- **Text encoders** in llama.cpp's layout go through their family's spec in `gguf_next/arch/text.py`, step by step: the tokenizer rebuilt from the metadata, the token table, tensors dropped, the key map to ComfyUI's names, fix-ups by name (Q/K un-permutation, Gemma's norms, GPT-OSS's split experts), and an optional vision tower from the `mmproj` file next to it. The state dicts are byte for byte 0.1.3's, apart from what 0.2 adds: Gemma 4's vision tower and the GPT-OSS mapping.
- **Two backends**. The classic path (the default) wraps each tensor in a `GGMLTensor`, the class 0.1.3 used. The dynamic VRAM path (`dynamic_vram` = on) wraps them in ComfyUI's `QuantizedTensor` with a GGUF layout, and marks the tensors that view the file unchanged as ComfyUI file slices. comfy-aimdo then reads them straight from the file.

## Computing with a quantized weight

- **Layers** (`ops.GGMLOps`) dequantize their weight on every call and compute in the model's dtype. Embeddings dequantize only the rows they look up; ComfyUI's MoE experts (GPT-OSS, Ming-Image) dequantize one expert at a time, when its tokens run.
- **Kernels**:
  - On NVIDIA GPUs, each quant type's 0.1.3 kernel is compiled by inductor in a mode that rounds every intermediate result as the eager kernel does (`emulate_precision_casts`). One fused kernel replaces 5–20 elementwise ones, the cast to the output dtype included. Before a type's kernel first runs on a GPU it is checked against the eager kernel on ordinary and special values. Any difference, or a kernel that can't be built, means the eager kernel for that type, with one warning. The kernels are 1.3–29× faster per type than 0.1.3's, with the same bits.
  - While `torch.compile` traces a model (TorchCompileModel), the eager kernels are traced, as in 0.1.3.
  - On the CPU and other devices, 0.1.3's kernels run.
  - `compile_dequant` and `precise_dequant` compute in float32 and round once.
- **INT8 compute** (`gguf_next/kernels/int8.py`, after 0.2.1), the default for diffusion models where the hardware is fast at it: a Linear layer's blocks become INT8 instead of bf16 on every call and are multiplied by comfy_kitchen's `int8_linear` (NVIDIA, AMD), by torch on a Mac, by oneDNN on a CPU. A GPU has to prove faster in INT8 than in float first. Every layer is checked against its float output at its first call ([models.md](models.md#gguf-backend-options-and-gguf-inspect-02)).
- **LoRA**. A LoRA patch stays outside the quantized weight and is applied after dequantization on every call, as in 0.1.3. The end of a plain LoRA's math (scale, round, add, round) runs as one fused kernel that gives ComfyUI's bits. The turbo LoRA's cost on an Anima step fell by a third (0.30 → 0.19–0.21 s).
  - That default loses part of a LoRA whose change is smaller than bf16 can resolve, a turbo LoRA for example: in 0.1.3 and in city96's pack too. GGUF Backend Options offers two ways that keep it whole: `lora_mode` bypass, and `precise_dequant`.
- **VRAM**. ComfyUI only budgets a weight's dequantized output (2 bytes per element). The loader makes the model's `memory_required` include what dequantizing the largest weight needs, as 0.1.3 did and with 0.1.3's formula, since a different amount changes how much of the model ComfyUI loads. GGUF weights are never pinned.
  - Weights that don't fit in VRAM go to an NVIDIA or AMD GPU ahead of their layer (`gguf_next/classic/prefetch.py`, after 0.2.1): while one layer computes, a helper thread copies the next one's blocks through a pinned buffer on a stream of its own. Two buffers of the largest weight's size are all it takes, and they are given back when sampling ends. Same bits. Off with `--disable-async-offload`, and for models with LoRAs that compute in float, which need that VRAM.
  - A kernel that runs out of memory is tried once more with torch's cache emptied, and stays in use for later calls.
- **RAM** (classic path):
  - A model larger than free RAM stays memory-mapped instead of being copied into RAM. Since 0.2, unloading it points its weights back to the file instead of copying them into RAM.
  - Freed weight buffers go back to the system after every load and unload (glibc).
  - Releasing the memory map copies on the host, not through the GPU.

## Per-model options

The patcher holds an `Options` value: the Advanced loader's `dequant_dtype`, `patch_dtype` and `compile_dequant`, the Legacy flag and the Backend Options. `clone()` copies it. When ComfyUI loads a patcher, every GGUF layer of the model reads the options from one shared slot.

Clones that differ in options also get their own patch identity (`patches_uuid`). ComfyUI therefore loads a clone anew when it switches between two clones of one model. Layers built outside the GGUF loaders, and models passed through the Legacy node, read 0.1.3's process-wide state, which the loaders still record on every run.

## Tools

- `tools/convert.py` turns a safetensors or ckpt model into a BF16 / F16 GGUF, one tensor at a time. The bytes are those of the converter before 0.2. Tensors with more than 4 dimensions are stored as 4, with their shape in the metadata.
- `tools/lcpp.patch` teaches llama.cpp's `llama-quantize` the image architectures. `tools/lcpp_patch.py` generates its architecture lists from `gguf_next/arch/lcpp.py`, so the patch knows every architecture `convert.py` writes; the tests check that.
- [tools/README.md](../../tools/README.md) has the steps.

## Measured on this project's machine

RTX 3050 Laptop (4 GB), 15 GB RAM, NVMe, Linux, ComfyUI 0.46.4, torch 2.12. Each figure is a median over 3 or more rounds alternating 0.1.3 and 0.2, unless the PLAN says otherwise.

| | 0.1.3 | 0.2 |
| --- | --- | --- |
| Anima Q4_K_M, s/step at 512² / 1024² | 0.612 / 1.688 | 0.383 / 1.450 |
| the same with its turbo LoRA, 1024² | 1.991 | 1.655 |
| Qwen3-VL-8B, Qwen3.5-9B: load + first prompt | 13.4 s, 21.0 s | 6.2 s, 9.5 s |
| Gemma 4 E2B text encoder: file to state dict, cold | 41.4 s | 2.2 s (with its vision tower, which 0.1.3 didn't load) |
| Anonymous RAM after switching Anima ↔ Qwen-Image 2.1 | 4.0–5.6 GiB | 2.9 GiB |
| LTX-2.5 Q4_K_M (14.6 GiB, 15 GiB RAM), `dynamic_vram`, s/step | 13.7 / 18.3 | 8.0 / 9.5 |

Every image in these runs was bit for bit 0.1.3's, and so was every video on the classic path. On a 4 GB GPU the LTX-2.5 latent with `dynamic_vram` is not the classic path's (relative L2 difference 0.39). The first job of a session is slower, because the kernels compile (each type's first step: 0.4–3 s; later sessions use inductor's disk cache). The details are in [PLAN.md](../../PLAN.md) and [CHANGELOG.md](../../CHANGELOG.md).
