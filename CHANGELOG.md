# Changelog

## Unreleased (main)

- **INT8 compute on NVIDIA GPUs and CPUs, the new default for diffusion models.** The GGUF loaders use it wherever it measures at least 1.15 times as fast as float math on the GPU at hand, and on CPUs with fast INT8; `compute` in GGUF Backend Options (`auto`, `int8`, `float`) chooses. `float` gives the images of 0.2 bit for bit, and so does GGUF Legacy Processing for 0.1.3's. `precise_dequant`, and the Advanced loader's `dequant_dtype` or `patch_dtype`, turn `auto` back to float math. The weights stay packed in VRAM; one Triton kernel per call unpacks a layer straight to INT8, rotated and with one scale per row (`gguf_next/kernels/int8.py`), and comfy_kitchen's `int8_linear` multiplies it with activations quantized on the fly.
  - A regular GGUF next to ComfyUI's native INT8 ConvRot file of the same model, RTX 3050 Laptop (4 GB), ComfyUI 0.46.4, s/step (GGUF in float / GGUF in INT8 / native INT8 file): Anima 1024² at cfg 4.5 2.84 / 1.53 / 1.58; Anima 2048² with a LoRA 18.2 / 14.1 / 14.8; Qwen-Image 2.1 at 1024², partly offloaded, 4.96 / 2.4 / 2.2–2.7. The files are 1.4 and 4.2 GB against 2.7 and 7.3 GB.
  - Earlier measurements at cfg 1, float → INT8, RTX 3050 Laptop (4 GB), s/step: Anima Q4_K_M 1.44 → 0.87 at 1024² and 0.41 → 0.22 at 512²; Qwen-Image 2.1 Q4_K_M at 1024² 5.23 → 2.68, with the viggle LoRA r256 6.9 → 3.3; MiniMax H3 Q4_K, streamed from disk, 9.6–11.3 → 8.2–8.9 on a short clip. Single layers of LTX-2.5 and MiniMax H3 in VRAM: 2.5–3.1× faster; whole LTX-2.5 generations weren't compared.
  - It changes the results: one Anima prediction is 1.8–13% off float32 compute of the same file (bf16: 1.3–9%, another quant of the model: 7–34%). Five Anima images at 768² and 20 steps against `precise_dequant`: PSNR 25.8 dB on average in float, 24.6 in INT8; the composition stays, at 8 steps a pose changed once. Compared by eye on 10 more Anima prompts, one Qwen-Image photo with and without a LoRA and two 4-step MiniMax clips, where one changed visibly in the background.
  - Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and Q2_K to Q6_K are decoded inside the kernel, in 0.25–0.33 ms for an 8192×2048 weight, 1.8–3.7× faster than the default path unpacks it to bf16. molbal's Q8_CR and Q4_CR weights are rotated codes already and are multiplied as they are. Other types (IQ, TQ, FP4) are dequantized to fp16 first.
  - `int8_max_error` (3% by default): at its first call every layer is compared with its float output on the model's own activations, and a layer further off keeps computing in float. The console and GGUF Inspect report the result (every layer of Anima, Qwen-Image 2.1 and MiniMax H3 passes: 0.8–1.2% in the median, 2.1% at most).
  - On a CPU oneDNN multiplies (AVX-512 VNNI, AVX-VNNI, AMX), if INT8 proves right and faster than float32 there (CPUs without VNNI or AMX saturate and are refused); the INT8 weights take one more byte of RAM per value, as long as a quarter of the RAM stays free. Anima Q4_K_M at 512² on a Core i5-11400H: 11.1 → 6.2 s/step after a slower first step. AMX and AVX-VNNI weren't tried. Not on Macs.
  - If a kernel fails its check on a GPU, or fails later, that quant type goes back to the default path, with one warning. Needs an RTX 20xx or newer and comfy_kitchen's `int8_linear`. Not checked on other GPUs or on Windows.
  - Without Triton (most Windows machines) comfy_kitchen's quantizer turns the dequantized weight into INT8. With Triton hidden on the RTX 3050: Anima 1024² at cfg 4.5 3.07 → 1.9 s/step, Qwen-Image 2.1 5.7 → 3.3. It also takes over where Triton is installed but its kernels fail.
  - AMD RX 7000 and 9000 (RDNA3, RDNA4) on ROCm, through comfy_kitchen's HIP kernels. The unpacking kernels compile for gfx1030, 1100, 1201 and 942, and comfy_kitchen's AMD code passes with stand-ins for its compiled kernels; nothing was run on an AMD GPU.
    - RX 9000: off with comfy-kitchen 0.2.42 and 0.2.43, whose INT8 product is now and then wrong there (their #380, #399).
    - RX 9000: no fp32 matrix products, neither in INT8 compute nor for ConvRot files: they can end the process there (ROCm/hipBLASLt#2302).
    - A GPU without matrix cores next to it, usually the processor's own, turns INT8 off in comfy_kitchen; the message now says to use `--cuda-device`.
  - Macs with torch 2.16 or newer, through `torch._int_mm` and the Metal kernels of `gguf_next/kernels/metal_int8.py`. Meant for the M5; before it there is no fast INT8 product and `auto` should stay in float. Tested on a virtual M1 (GitHub's macOS runner, torch 2.16), within 2% of exact math; not on an M5, and no whole image yet.
  - With `--fast fp16_accumulation` ComfyUI computes some MLP layers without calling them, which would leave them out of INT8; models that compute in INT8 now ask for the call.
- **Weights that don't fit in VRAM are read ahead** (NVIDIA GPUs, `gguf_next/classic/prefetch.py`). They used to be copied while the GPU waited. Now a helper thread brings the next layer's blocks through a pinned buffer while the current one computes, through two buffers that are given back after sampling. Same bits. Qwen-Image 2.1 Q4_K_M at 1024²: 2.65 → 2.4 s/step in INT8, 5.2–5.5 → 4.8–5.0 in float. Not used with `--disable-async-offload`, nor for models with LoRAs that compute in float. On AMD GPUs too, untested.
- **Fixed: running out of memory turned a fast kernel off.** One out-of-memory error in a type's compiled dequantization kernel made 0.2 use the eager kernel, which needs more memory, for the rest of the session. The kernel is tried once more with torch's cache emptied, and stays in use.
- **Fixed: a LoRA whose product doesn't fit in VRAM was skipped for that layer**, while the job reported success. It is applied some rows at a time.
- **Fixed on `main`: INT8 compute ran out of memory** on a 4 GB card once a second model followed the first. The row scales of the layers were hundreds of small tensors, made among the first step's activations and kept after the model was unloaded; each held a 32 MB piece of torch's pool (14 MB of scales, 1.3 GB held). They are one allocation now and leave with the model. The check at a layer's first call looks at the weight in pieces.
- **Apple GPUs (MPS): dequantization in Metal.** On a Mac the eager kernels split every block into strided views and convert, shift and multiply them in separate passes, several reads and writes of each weight per step: Anima Q8_0 at 1024² ran about 1.5 s/step slower than its BF16 file on an M4. `gguf_next/kernels/metal.py` dequantizes Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K in one Metal kernel each, writing fp16 or, for a bf16 model, bf16 directly. Each value is computed with the eager kernel's operations and roundings, and each (type, output) runs only after a probe on the device matched the eager kernel bit for bit (any NaN counts as NaN); otherwise, or if the shaders don't compile, the eager kernels stay.
  - Checked on an M4 (16 GB, macOS 15.7, torch 2.15, ComfyUI Desktop 0.48): bit for bit with the eager kernels on the probes, on about 500,000 random and special-value blocks per type and on every tensor of Anima Q8_0, in fp16 and bf16. One 3072×12288 weight dequantizes in 1.4–2.4 ms instead of 11–55 ms. Anima Q8_0 at 1024² in ComfyUI runs within about 0.2 s/step of the BF16 file (about 19.5 s/step, alternating runs) and loads 2.2 instead of 4.0 GB.
  - Not checked yet: a whole image compared bit for bit with 0.2.1's on the Mac, other Apple chips, other macOS versions.
  - Other quant types (IQ, TQ, MXFP4, NVFP4, Q8_K) keep the eager kernels on MPS. The compiled exact tier stays CUDA-only: inductor's Metal kernels include torch's `c10/metal` headers, which ComfyUI Desktop's torch doesn't ship.
- `tests/mps_bench.py` times the eager and Metal kernels on a Mac with a bit check, and one linear layer with a plain weight against a quantized one.

## Next 0.2.1

Fixes for converting Qwen-Image-Edit-2511 and for building the llama.cpp patch, from [PR #4](https://github.com/Zrn59/ComfyUI-GGUF-Next/pull/4) by cynodesmus. The nodes compute as in 0.2.0.

- **Qwen-Image and Qwen-Image-Edit checkpoints were refused by `convert.py`** (Qwen-Image 2.1 was not) with "Model architecture not allowed for conversion": they have `transformer_blocks.0.attn.norm_added_k.weight`, the key that marks a diffusers-format Flux, and Flux is checked first. A banned key now moves detection on to the next architecture; a diffusers Flux, which nothing else matches, is still refused. The loader uses the same detection for sd.cpp GGUFs without architecture metadata: Qwen-Image files are now named as such in the log instead of being handed to ComfyUI's own detection, with the same tensors.
- **`convert.py` reads safetensors files with plain reads instead of a memory map.** On Windows, mapping a 40+ GB checkpoint could end the process at the commit limit (reported in the PR). On Linux a 4.2 GB model converts in 13–20 s instead of 16–28 s, with 0.6–0.7 GB of resident memory instead of 1.5–3.4 GB (which counted the mapped file), and the output is byte for byte the same. The tensors keep `load_file`'s order; where several empty tensors share an offset, safetensors' own order changed from run to run, this one is stable.
- **`tools/lcpp.patch` for llama.cpp v1.1.0**: according to the PR, 0.2.0's patch didn't build, because the `n_dims` it used was missing from `llama_tensor_weight`, and 0-element tensors (Qwen-Image-Edit-2511's `__index_timestep_zero__`) hit asserts and a division by zero when written. Both are fixed. The PR's author built it with MSVC on Windows and quantized Qwen-Image-Edit-2511 to Q5_K_M and Q2_K with it; it was not built here.
- Tests: the banned-key detection, 0-element tensors through the converter and the loader.

## Next 0.2.0

A ground-up redesign of everything behind the six nodes, milestone by milestone. How it is built and what it stays compatible with: [docs/en/architecture.md](docs/en/architecture.md); the plan and every measurement: `PLAN.md`. Measured on an RTX 3050 Laptop (4 GB) with 15 GB of RAM against 0.1.3; in every run the images and conditionings were bit for bit 0.1.3's, and so were the videos on the default classic path. Exceptions: on a 4 GB GPU the LTX-2.5 latent with `dynamic_vram` is not the classic path's (relative L2 difference 0.39); Gemma 4 12B, which 0.1.3 can't run on a 4 GB GPU, can't be compared: its conditioning on the GPU is 2.5·10⁻³ away from what 0.1.0 gave on the GPU.

### Summary
- **Same results.** The six nodes keep their interface, and their defaults give 0.1.3's results bit for bit, apart from four fixes: the Advanced loader's `dequant_dtype`, `patch_dtype` and `compile_dequant` belong to the model it loads (in 0.1.3 the last loader set them for every GGUF model), `compile_dequant` rounds once from float32, and hook (scheduled) LoRAs reach quantized weights. The console names the setting when one of these changes a model's results, and the new node **GGUF Legacy Processing (v0.1.3)** brings back 0.1.3's results bit for bit.
- **Faster.** Dequantization kernels compiled on NVIDIA GPUs with the same bits, 1.3–29× faster per type: Anima Q4_K_M 0.612 → 0.383 s/step at 512² and 1.688 → 1.450 at 1024², with its turbo LoRA 0.914 → 0.571 and 1.991 → 1.655. The LoRA math is one fused kernel with ComfyUI's bits. The first steps of a session compile the kernels.
- **Text encoders** open with the pack's own GGUF reader: 4.5–20× faster from the file (Gemma 4 E2B 41.4 → 2.2 s), load and first prompt in ComfyUI 13.4 → 6.2 s for Qwen3-VL-8B and 21.0 → 9.5 s for Qwen3.5-9B. New: GPT-OSS (Lens) from llama.cpp's GGUFs, Ming-Image, image input for Qwen3.5 and Gemma 4. Large token tables need 2.0 instead of 6.9 GB of RAM to load.
- **Memory.** RAM after switching between models: 2.9 GiB instead of 4.0–5.6. Unloading a memory-mapped model costs no RAM (it took 2.1 GiB). On 4 GB, Qwen-Image 2.1 Turbo Q4_K_M at 1024² and Gemma 4 12B, which ran out of VRAM in 0.1.3, run; the sd.cpp Qwen-Image 2.1 Q4_0 file still needs `--reserve-vram 1`.
- **Works now**: saving and merging GGUF models (ModelSave, CheckpointSave, CLIPSave, the merge nodes), which failed in 0.1.3.
- **`dynamic_vram`** reads GGUF weights straight from the file: LTX-2.5 Q4_K_M, larger than RAM, 13.7 → 8.0 and 18.3 → 9.5 s/step. It stays off by default: under VRAM pressure ComfyUI may batch differently there, which changes the image.
- **New nodes**: GGUF Legacy Processing (v0.1.3); GGUF Backend Options, opt-in processing that changes results a little (`precise_dequant`, `lora_mode` bypass, `lora_vram_reserve`); GGUF Inspect, a report on a loaded model.
- **Found**: the default LoRA path, in 0.1.3 and city96's pack alike, loses part of a LoRA whose change is below bf16's resolution (Anima's turbo LoRA: 71% arrives in the median layer). Backend Options' bypass and `precise_dequant` keep all of it; the default stays 0.1.3's.
- **Tools**: `convert.py` converts one tensor at a time (a 4.2 GB model: 21 → 7.5 s, 4.4 → 0.4 GB, the same bytes) and needs no `fix_5d_tensors.py` step for Wan and HunyuanVideo; the llama.cpp patch is generated from the pack's architecture list. 0-element marker tensors (e.g. Qwen-Image-Edit-2511's `__index_timestep_zero__`) are preserved through quantization with their full shape.
- **Requirements** unchanged: ComfyUI v0.3.68 or newer, `gguf>=0.13.0`.

The details below are grouped by milestone, in the order they were done.

### M1: compatibility harness
- The frozen interface is now checked automatically. `tests/compat/` holds the interface of every release (city96 at the fork point, GGUF-Next 0.1.0 to 0.1.3), taken through ComfyUI's own custom-node loader. Every node must stay compatible with all of them: same ids, display names, category and outputs, inputs in the same order with the same types, options and defaults, function parameters in the same positions. Widget values saved by every release must land on the same inputs. The model of the frontend's restore was checked against the real ComfyUI frontend 1.59.6: 0 mismatches.
- Other node packs that call into ComfyUI-GGUF (ComfyUI-MultiGPU, ComfyUI-KJNodes, ComfyUI-Trellis2-GGUF, the image metadata extension, WanVideoWrapper) are tested with this pack installed as a drop-in `ComfyUI-GGUF`.
- A contract test lists every ComfyUI function and method the pack calls or overrides. It found that `GGUFModelPatcher.patch_weight_to_device` does not accept `return_weight` / `force_cast`, so saving a GGUF model fails on current ComfyUI (to be fixed in M5).
- CI tests ComfyUI v0.3.68 (the oldest version this pack works with: its `cast_bias_weight` wrapper needs the `offloadable` parameter), v0.46.4 and master, gguf-py from llama.cpp master, and Windows (CPU).
- Docs: GPT-OSS and Ming-Image text encoders do not load from any GGUF (the docs said GPT-OSS loads from GGUFs with ComfyUI tensor names); planned for 0.2.

### M2: correctness comparators
- `bench/compare.py` runs the same scenarios with 0.1.3 (extracted from git) and with the current code, every scenario in a fresh interpreter, and compares every tensor bit for bit (NaN payloads and signed zeros included). The scenarios:
  - every quantized type on normal, random and special blocks with every dequant and output dtype;
  - the state dicts of 29 synthetic GGUFs covering every diffusion layout and text-encoder family, and of local files;
  - GGUF layers;
  - 24 LoRA runs over every adapter type ComfyUI has, also with the model partly or fully offloaded;
  - `torch.compile`, and `compile_dequant` on every quantized type;
  - hook LoRAs, ModelMerge and model saving;
  - the six nodes with every option value, recording what each hands to ComfyUI and gets back.

  `tests/test_compare.py` runs it in pytest and CI. Details in [docs/en/testing.md](docs/en/testing.md#comparison-with-013).
- `bench/e2e.py` runs whole generations through a throwaway ComfyUI server per side. It compares latents, conditionings and memory decisions (batch shapes, full or partial loads, dynamic VRAM staging, unloads) across 13 jobs in three configurations: full load, partial load and compile. 0.1.3 runs twice first, to tell non-determinism from differences.
- Both comparators pin what `torch.compile` output depends on: an empty inductor cache per process, no shape profile carried over from earlier runs, and inductor's deterministic mode. Without that, 0.1.3's own compiled output differs between runs.
- With that pinned, 0.1.3 is deterministic in every scenario and every end-to-end job, on CPU and CUDA. The comparators find no difference between 0.1.3 and this branch, whose runtime code is still 0.1.3, including on all 11 local GGUF files (70.9 GB, 10,246 tensors).
- `bench/mutants.py` checks the comparators themselves with 29 deliberate changes to a copy of 0.1.3. All 26 changes that alter what a user gets were flagged; the 3 controls are not.
- Found in 0.1.3, to be fixed in 0.2:
  - scheduled (hook) LoRAs skip quantized weights;
  - `dequant_dtype` set on one Advanced loader changes other GGUF models;
  - saving a GGUF model fails (`only Tensors of floating point dtype can require gradients`);
  - ModelMerge with a GGUF model as the second model fails (`'Linear' object has no attribute 'temp'`). Without that key it would receive raw quantized blocks (`The size of tensor a (256) must match the size of tensor b (144)`).

### M3: benchmarks, profiles and spikes
- `bench/run.py` compares 0.1.3 (extracted from git) with the current code: ABBA rounds, a fresh ComfyUI server per side and round, the model files dropped from the page cache first, and a cool-down to 60 °C before each server. The report gives each side's median and the ratio with a bootstrap 95% interval. A difference counts only when the interval excludes 1 and the effect is larger than both the noise floor and the round-to-round spread. Every job's latent is also compared bit for bit across all runs. The machine runs quiet (≥ 10 GiB free) or under a cgroup memory limit.
- Suites: dequantization of every quantized type, GGUF Linear layers with and without a LoRA, Anima, Qwen-Image 2.1, four text encoders, switching between two models, LTX-2.5 and MiniMax H3 (larger than this laptop's RAM), plus profiles. `PLAN.md` has every number.
- The noise was measured by running 0.1.3 against itself. Step times agree within 0.26% in every end-to-end suite. First steps, disk reads and the RAM left after model switches vary by 2–60% between identical runs. With the floors alone, 12 comparisons of identical code in the server suites came out "faster" or "slower"; with the spread rule, none.
- Baselines of 0.1.3 on an RTX 3050 Laptop (4 GB) with 15 GB RAM: Anima Q4_K_M 0.611 s/step at 512² and 1.68 at 1024²; the turbo LoRA adds 0.30 s/step; Qwen-Image 2.1 at 1024² 6.0 s/step; LTX-2.5 (larger than RAM) 15–30 s/step.
- Where the time goes (profiles): 0.1.3's dequantization takes 0.31–0.36 s of every Anima step, 58% of a 512² step and 19% at 1024², and the GPU is 95–99% busy. Faster exact kernels would therefore shorten the step directly; inductor's fused kernels do the same work in a seventh of the time. The LoRA math takes another 0.29 s per step.
- Found in 0.1.3, to be fixed in M5:
  - Qwen-Image 2.1 at 1024² on 4 GB: the second run in a session runs out of VRAM. Once the text encoder's output is cached, more of the model gets loaded, and the dequantization reserve does not cover the offloaded layers. After two such errors, the next run with a LoRA gives a different image each time.
  - Gemma 4 12B (LTX-2.5's text encoder) runs out of VRAM on a 4 GB GPU; on the CPU it encodes a prompt in about 104 s, half of it dequantization.
  - Switching back and forth between two models grows the anonymous RAM by 1.3–1.5 GiB over three switches, and Anima runs 1.3% slower after the first switch.
  - LTX-2.5, larger than RAM: the second run in a session is 3.5× slower than the first. Its page faults read 4 KiB at a time once most of the model sits in the page cache. Under an 8 GiB memory limit every run takes 17 s/step.
- The dynamic VRAM path gives bit-identical images whenever it makes the classic path's batching decision. Under VRAM pressure it can batch cond and uncond where the classic path does not, and then the whole image changes (Anima 1536² cfg 4). Making it the default needs that decision to match.
- Spikes for later milestones: inductor's `emulate_precision_casts` compiles every type's dequantization exactly (100 of 100 cases, 5.8× faster than eager in the median), and one fused kernel applies a LoRA bit-identically to ComfyUI's math, 1.9× faster.

### M4: GGUF reader
- GGUF files are read by the pack's own reader (`gguf_next/format/reader.py`) instead of gguf-py's `GGUFReader`. The tensors are the same views of one read-only memory map, so every state dict is byte for byte 0.1.3's: checked on the 29 synthetic files of the comparator and on all 11 local model files (70.9 GB, 10,246 tensors, Gemma 4's tokenizer rebuilt from its file included). Metadata arrays are decoded only when they are needed. Opening a llama.cpp text encoder, whose tokenizer arrays hold 150k–260k strings, takes 40–110 ms instead of 7–18 s.
- Text encoders are opened once: 0.1.3 read the file a second time to rebuild a Gemma, T5 or Mistral tokenizer. Tokenizer blobs are built without a Python int per byte.
- Loading a text encoder into a state dict (`bench/run.py --suite load`, cold file, median of 3 rounds):
  - Gemma 4 E2B: 41.4 s → 2.0 s;
  - Qwen3.5-9B: 15.1 s → 3.4 s;
  - Qwen3-VL-8B, Qwen2.5-VL-7B and Qwen3-VL-32B with their mmproj: 8.6–8.7 s → 1.1–1.4 s.

  The process holds 0.05–0.48 GiB less RAM afterwards. The Gemma 4 12B of LTX-2.5 (ComfyUI layout) loads in 4.2–4.5 s either way, since its time goes into dequantizing its 2 GB token embedding.
- In ComfyUI, loading and encoding the first prompt takes 13.4 → 6.2 s with Qwen3-VL-8B, 20.9 → 13.2 s with Qwen3-VL-32B and 21.0 → 9.5 s with Qwen3.5-9B (`te` suite, 3 rounds). The conditionings are bit for bit 0.1.3's in all 6 runs.
- Split models (`name-00001-of-00003.gguf`, from llama.cpp's `gguf-split`) load through their first part. Picking another part gives an error that names the first.
- ggml's type table and the IQ quants' lookup tables are part of the pack (`gguf_next/format/qtypes.py`, `iq_tables.py`, checked against gguf-py in the tests). Files with types the installed gguf-py doesn't know load: MXFP4, NVFP4 and Q1_0 with gguf-py 0.13. The pack also loads and dequantizes without gguf-py installed. A type is still handed out as gguf-py's own enum member when gguf-py knows it, as before.
- Every count, length and offset in a header is checked against the file size, and the work a header can ask for is capped. Damaged, truncated, big-endian (whose tensors 0.1.3 read wrong) and version 1 files get an error that says what is wrong. In the tests, 3,000 randomly damaged headers each either read or raise that error.
- Tensors with more than 4 dimensions load (gguf-py master refuses them).

### Text encoders: lower RAM peak at load (from M5)
- Token embeddings of 64k+ rows are dequantized to fp16 at load, as in upstream. This now happens 16M elements at a time, into the output tensor: the same bytes (every quant block decodes on its own), with the kernels' temporaries the size of one chunk instead of the whole table. RAM peak while loading (`bench/run.py --suite load` against M4, 3 rounds):
  - LTX-2.5's Gemma 4 12B: 6.8 → 2.0 GiB;
  - Qwen3-VL-32B: 3.8 → 1.6 GiB;
  - Qwen3-VL-8B: 3.0 → 1.3 GiB;
  - Qwen2.5-VL-7B: 2.6 → 1.3 GiB;
  - Qwen3.5-9B: 5.0 → 3.5 GiB;
  - Gemma 4 E2B: 2.0 → 0.9 GiB.

  The RAM held after the load is unchanged.
- Loads from a file not yet in the page cache stay as fast: one parallel pass reads the raw table before the chunks. The chunks alone faulted the memory-mapped pages in short runs, and LTX-2.5's encoder took 4.2 s instead of 3.9 s. Afterwards the heap's free pages go back to the system (glibc). The Qwen-VL encoders still take 0.1–0.2 s longer (1.0–1.5 s), the cost of copying each chunk into the output.

### M8: exact fused LoRA math
- A LoRA on a GGUF model is applied on every step, after dequantization. ComfyUI ends each plain LoRA patch with three elementwise passes over the weight: an fp32 multiply, a rounding to the weight's dtype and an add. On CUDA with Triton they are now one kernel that rounds the same way, so weights and images stay bit for bit those of 0.1.3 and of ComfyUI's own math. A Linear layer with a rank-32 LoRA is 7–19% faster per forward (`bench/run.py --suite layer`, 5 rounds). Anima Q4_K_M with the turbo LoRA (`e2e-quick`, 3 rounds): 0.912 → 0.789 s/step at 512² (−13.5%) and 1.978 → 1.857 s/step at 1024² (−6.1%), with a 95 MiB lower VRAM peak. The first LoRA step of a session takes about 0.3 s longer: the kernel's check and Triton's start.
- Before the kernel first runs on a GPU for a dtype, it is checked against ComfyUI's expression on special values (inf, NaN, signed zero, subnormals, extreme strengths). A mismatch or a failure turns it off for the session, with one warning. Other patch types (DoRA, LoHa, LoKr, OFT, offsets, `patch_dtype`), the CPU and machines without Triton use ComfyUI's math unchanged.
- Under `torch.compile` (TorchCompileModel) the traced graphs stay 0.1.3's, so compiled output doesn't change either (until M6, see `PLAN.md`).

### M9: exact compiled dequantization
- On NVIDIA GPUs (CUDA; ROCm untested), dequantization runs as one compiled kernel per weight instead of 5–20 eager ones. These are 0.1.3's own kernels compiled by inductor with `emulate_precision_casts`, which keeps every rounding, so images stay bit for bit those of 0.1.3. The cast to the model's dtype is part of the kernel. Per weight 1.3–29× faster: Q4_K 4.5×, Q5_K 5.4×, Q6_K 2.6×, IQ types 5–29× (`bench/run.py --suite micro-cuda`, 3 rounds). Anima Q4_K_M with M8 (`e2e-quick`, 3 rounds): 0.611 → 0.382 s/step at 512² (−37.5%) and 1.680 → 1.446 at 1024² (−14%); with the turbo LoRA 0.914 → 0.571 and 1.981 → 1.636. Every latent is identical to 0.1.3's.
- Before a type's compiled kernel first runs on a GPU, it is checked against the regular kernel on sane, random and special-value blocks. A mismatch or a failed compile falls back to the regular kernel with one warning; three types failing turn compiling off for the session.
- The first steps of a session compile and check the kernels of the model's types. For Anima Q4_K_M that's 5 s with an empty inductor cache (its first job: 10.8 s instead of 8.4) and about 2 s in later sessions, which start from inductor's disk cache. At 512² each step is then 0.23 s faster. The compiles run in ComfyUI's own process with inductor's autotuning off. Its default pool of compile workers held about 5.7 GB of RAM in 13 processes, and its autotuning picked kernels up to 4× slower in some processes.
- Not used under TorchCompileModel (the model is compiled from the regular kernels, as before), with `compile_dequant` (unchanged) and on the CPU, where inductor's C++ code rounds half-precision math differently.

### M5: classic backend
- Saving a GGUF model works. ModelSave, CheckpointSave and CLIPSave write each GGUF weight as the model computes with it: dequantized to the model's compute dtype, with its LoRA applied. The file is an ordinary safetensors checkpoint. In 0.1.3 saving failed (`only Tensors of floating point dtype can require gradients`).
- Merging works with a GGUF model as the second model (ModelMergeSimple, ModelAdd, ModelSubtract, the CLIP merges): it hands over dequantized weights. In 0.1.3 the merge failed on the VRAM estimate's fake `temp.weight` key, and behind it on raw quantized blocks.
- Everything that worked in 0.1.3 gives the same bits: `bench/compare.py` and `bench/e2e.py` find no difference. `bench/compare.py` now lists differences made on purpose (saving and merging, where 0.1.3 raised an error) instead of failing on them.
- RAM over a session. Loading and unloading models frees thousands of weight-sized buffers that glibc kept inside the process; they now go back to the system after every load and unload (Linux). Switching between Anima and Qwen-Image 2.1 four times each (`switch` suite, 3 rounds against 0.1.3): after every Anima job but the first the process holds 2.9 GiB instead of 4.0–5.6 GiB, and after the Qwen-Image jobs 4.7 instead of 5.6 GiB. Because free RAM is now measured right, the automatic `mmap_policy` copies a model into RAM a little more often.
- Models kept memory-mapped (bigger than free RAM, or `mmap_policy` = `keep mmap`): unloading points the weights that were on the GPU back to the file instead of copying them into RAM. Qwen-Image 2.1 Q4_K_M with 2.3 GB on the GPU (`unload` suite, 3 rounds): an unload added 2.1 GiB of RAM and took 0.82 s; now it adds nothing and takes 0.07 s, and loading the model again takes 0.42 s instead of 0.50 s.
- The first load of a model copied into RAM copies its offloaded layers on the CPU, not through the GPU and back.
- Found in 0.1.3: on a 4 GB GPU, Qwen-Image 2.1 at 1024² with the viggle LoRA lost the LoRA on 4–7 layers per job, a different set in every run. When a LoRA's math runs out of VRAM, ComfyUI logs an error and leaves that layer unpatched, and the job reports success. Since M9's kernels this happened in 1 of 6 viggle jobs (4 layers); the others are the same image, bit for bit, in every run. 0.1.3 also runs out of VRAM in a session's second Qwen-Image job, which since M9 runs (5.2 s/step). The benchmarks now count failed patches per job.
- Gemma 4 12B (LTX-2.5's text encoder) encodes on a 4 GB GPU since M9's kernels; with 0.1.3 it runs out of VRAM. Every other encoder's conditioning is 0.1.3's, bit for bit (`te` suite).
- LTX-2.5 and MiniMax H3, larger than or about as large as this laptop's RAM: the same latents as 0.1.3 in every run (`ltx`, `minimax`).
- Smaller:
  - large token embeddings (64k+ rows) are no longer allocated before their weights load (2 GB of commit charge for Gemma 4 12B on Windows, which doesn't overcommit);
  - the pack's `cast_bias_weight` wrapper passes every call on as made (0.1.3 always added `offloadable`, which ComfyUI before v0.3.68 doesn't take);
  - GGUF weights are never pinned, explicitly;
  - the duplicate-install warning no longer fires on ComfyUI-MultiGPU.
- Tried and dropped (details in `PLAN.md`):
  - copying a partly loaded model's quantized weights on ComfyUI's offload stream: same bits and 20% faster Qwen-Image steps, but on 4 GB the copies in flight pushed the viggle LoRA jobs out of VRAM on 60–112 layers, and twice the server aborted afterwards;
  - reading a memory-mapped model's next layers into the page cache ahead of use (`madvise`): a cold Gemma 4 12B encoded its first prompt in 15.3 instead of 19.4 s, but LTX-2.5 (14.7 GiB on 15 GiB of RAM) ran its first job at 33 instead of 15 s/step (12.6 without it): reading 512 MiB ahead tipped a model that barely misses the page cache into thrashing.

### M6: per-model options, hook LoRAs, GGUF Legacy Processing
- The Advanced loader's `dequant_dtype`, `patch_dtype` and `compile_dequant` belong to the model it loads. In 0.1.3 they were global: the last loader that ran set them for every GGUF model and text encoder in the session, so one loader could change the image of another model, or the conditioning of a GGUF text encoder, in the same workflow. In the comparator's cases, a model whose setting a later loader overwrote now computes 19 of its 28 layers differently from 0.1.3, as its own loader asked; a text encoder that took a later loader's setting, all 15.
- `compile_dequant` dequantizes in float32 (unless `dequant_dtype` names another dtype) and rounds once, which gives the nearest value to the float32 result; on NVIDIA GPUs that is one compiled kernel. 0.1.3's compiled kernels rounded differently in the last bits, so images made with `compile_dequant` change.
- Hook (scheduled) LoRAs, from ComfyUI's hook nodes, reach quantized weights. 0.1.3 skipped them silently: ComfyUI logged an error and the layer ran without the LoRA.
- New node **GGUF Legacy Processing (v0.1.3)** (category `bootleg`), with optional MODEL and CLIP inputs. GGUF models and text encoders passed through it compute exactly as with 0.1.3, bit for bit: with the last loader's settings, 0.1.3's `compile_dequant`, and no hook LoRAs on quantized weights. Other models pass through unchanged. End to end, a LoRA job and a `compile_dequant` job through the node give 0.1.3's latents and memory decisions.
- When a model computes differently from 0.1.3 because of these changes, the console says so once per model and setting, with the setting and the node's name.
- TorchCompileModel gives 0.1.3's results: the plan to put the new kernels into compiled graphs was dropped, since inductor's own fusion of 0.1.3's operations is as fast (`PLAN.md`, D10).
- Everything else is still 0.1.3's, bit for bit: `bench/compare.py` (CPU and CUDA) and `bench/e2e.py` find no other difference. The options cost nothing measurable: GGUF Linear layers run as fast as before them (`bench/run.py --suite layer` against M5, 5 rounds: all 48 cases within the noise, median ratio 1.002).
- The dynamic VRAM path (`dynamic_vram` = on) keeps 0.1.3's global options for now.

### M7: dynamic VRAM reads GGUF weights from the file
- With `dynamic_vram` on, ComfyUI's dynamic VRAM loader (comfy-aimdo) reads each GGUF weight straight from the file, into its pinned buffers or directly to the GPU, as it does for safetensors files. 0.1.3 copied every weight out of the file's memory map, so the page cache held the model a second time next to aimdo's buffers. On models about as large as RAM (RTX 3050 Laptop 4 GB, 15 GB RAM, 3 rounds against 0.1.3's dynamic path):
  - LTX-2.5 Q4_K_M: 13.7 → 8.0 s/step for a session's first job and 18.3 → 9.5 s/step for the second, peak RAM 12.2 → 9.8 GiB. 0.1.3's classic path took 12.6–15 and 25–70 s/step;
  - MiniMax H3 Q4_K: 8.0 → 5.6 and 8.4 → 6.1 s/step, peak RAM 10.9 → 9.8 GiB.
- The videos are not always bit for bit the classic path's: on a 4 GB GPU the LTX-2.5 latent with `dynamic_vram` differs from it (relative L2 difference 0.39). aimdo drops what it read from the page cache, so every job reads the model from disk again (MiniMax: 11.4 GiB per job instead of 0.6).
- The classic path stays the default: under VRAM pressure ComfyUI can batch cond and uncond together on the dynamic path where the classic path doesn't, and the image changes (Anima at 1536², cfg 4). Elsewhere, also in a 4 GiB memory limit, both paths give the same image.
- Reading from the file needs ComfyUI v0.18 or newer. Options on the dynamic path work as in 0.1.3.

### M10: GPT-OSS and Ming-Image text encoders, image inputs for Qwen3.5 and Gemma 4
- GPT-OSS, Lens's text encoder, loads from llama.cpp's GGUFs (for example ggml-org's gpt-oss-20b MXFP4) through CLIPLoader (GGUF) with type `lens`. Its tokenizer is rebuilt from the file. The conditionings are within cosine 0.997–0.998 of ComfyUI's own Lens text encoder, whose experts are re-quantized to NVFP4; the GGUF keeps the experts as published (MXFP4). It loads in 2.5 s and encodes a prompt in about 8 s on a 4 GB GPU.
- Ming-Image's and other MoE text encoders load from GGUFs with ComfyUI tensor names. ComfyUI builds their experts with an op the GGUF layers lacked, so 0.1.3 couldn't load them at all. The experts stay quantized and are dequantized one at a time, when their tokens run.
- Qwen3.5 and Gemma 4 text encoders take image inputs from their `mmproj` (ComfyUI's text generation): both name the red square and blue circle of a test image. Gemma 4's `mmproj` also holds an audio tower, which isn't loaded yet.
- An `mmproj` alone in its folder is used only if it fits the encoder's width: in a folder with two sizes of one model, 0.1.3 handed the larger model's `mmproj` to the smaller one, which then failed to load.
- A text encoder loaded without its `mmproj` stops with `MissingMmprojError` when an image reaches its vision tower, naming the encoder file, the folder the `mmproj` goes in and the projector type it needs. Before, it ran the tower on weights that were never loaded: Qwen-Image-Edit with Qwen2.5-VL finished with no error and a wrong conditioning (city96's pack stops with a shape mismatch). Prompts without an image work without the `mmproj`, as before, for every encoder.
- GGUF text encoders partly loaded onto the GPU no longer leave small parameters on the CPU that the model reads next to GPU activations (GPT-OSS's attention sinks, Gemma 4's vision clip bounds).
- Internal: the architectures are declared in one registry (`gguf_next/arch/`), shared by the loader and `tools/convert.py`. The state dicts of everything that loaded before are byte for byte 0.1.3's (the 29 synthetic files and 10 of 12 local files; the other two are Gemma 4 E2B with its new vision tower and GPT-OSS), and `bench/e2e.py` finds no other difference.

### M11: GGUF Backend Options and GGUF Inspect
- New node **GGUF Backend Options** (`bootleg`): opt-in processing for a GGUF model or text encoder that changes its results a little. Off by default; with everything off the model computes as without the node, bit for bit. GGUF Legacy Processing wins over it.
  - `precise_dequant`: every layer dequantizes in float32 and rounds once, and a weight with LoRAs gets them in float32 before that rounding. What `compile_dequant` does, for any GGUF model or text encoder, extended to patched weights. Anima Q4_K_M: 1–5% slower per step without a LoRA, 7–19% with its turbo LoRA.
  - `lora_mode` = `bypass`: plain LoRAs on quantized Linear layers run next to the layer instead of being added to the dequantized weight on every call. LoRAs on a slice of a fused weight (q, k, v) work; layers with other patch kinds stay exact. Anima Q4_K_M with its turbo LoRA: 0.578 → 0.475 s/step at 512², 1.640 → 1.603 at 1024². With many tokens (video) it would be slower.
  - Found on the way: the regular path (0.1.3's and city96's) loses part of a LoRA whose change is below bf16's resolution, since it adds the LoRA to a weight already rounded to bf16. Of Anima's turbo LoRA only 71% arrives in the median layer. Bypass and `precise_dequant` keep it: against the same generation computed in float32, PSNR 21.1 dB with bypass and 23.3 dB with `precise_dequant`, where the regular path gives 16.5 dB (512²). The default stays as it was (bit for bit 0.1.3's).
  - `lora_vram_reserve`: while the model samples, ComfyUI keeps VRAM free for the LoRA math of its largest patched weight, so it doesn't run out of memory there and silently skip that layer's LoRA. For Anima the loader's dequantization reserve already covers it.
- New node **GGUF Inspect** (`bootleg`): a text report on a model or text encoder (types and sizes, options in effect and how its results differ from 0.1.3, kernels per type, LoRAs, placement, VRAM reserves), also written to the log. Connect it to Preview Any to read it in the UI.
- Bench: `layer-options`, `options` and `options-ref` suites and `bench/quality.py` (PSNR of decoded images between variants). Tests: `tests/test_backend.py`.

### M12: tools
- `tools/convert.py` reads, converts and writes one tensor at a time. A 4.2 GB bf16 model converts in 7.5 s with 0.4 GB of memory, where it took 21 s and 4.4 GB plus 4 GB of mapped file. The output is byte for byte the same. It writes `<dst>.part` and renames it at the end, so a failed conversion leaves no broken file.
- Tensors with more than 4 dimensions (the patch embedding of Wan and HunyuanVideo) go into the file as 4 dimensions with their shape in the metadata, so there is no `fix_5d_tensors.py` step any more. The quantized model loads exactly as before (checked through llama-quantize).
- `tools/fix_5d_tensors.py`, for files converted before 0.2, failed on every file with NumPy 2.5 or newer; it works again. `fix_5d_tensors.py` and `read_tensors.py` read with the pack's own reader.
- `tools/lcpp.patch` is generated: `tools/lcpp_patch.py` fills `tools/lcpp.patch.in` from the architecture table in `gguf_next/arch/lcpp.py`. The result is byte for byte the previous patch and builds against llama.cpp v1.1.0; Anima quantized with it to Q4_K_M gets every tensor's type of the published file. The tests check that the patch knows every architecture `convert.py` writes. `.gitattributes` keeps the patch LF on Windows checkouts.
- torch 2.16 and newer load an old-format checkpoint (saved before torch 1.6, or with `_use_new_zipfile_serialization=False`) only with `weights_only=False`, which can run code from the file. `convert.py` doesn't do that: it stops with an error that says how to re-save the file. Zip checkpoints and safetensors convert as before.

## Next 0.1.3

### Loaders
- No environment variables are read any more: `GGUF_COMPILE_DEQUANT` and `GGUF_RELEASE_MMAP` are gone. `compile_dequant` stays an option of Unet Loader (GGUF/Advanced), and the mmap behaviour is its new `mmap_policy` option (auto / copy to RAM / keep mmap). The Comfy Registry's scanner flagged every version for reading them.
- New `model_dtype` option on Unet Loader (GGUF/Advanced): dtype of the unquantized weights and of the computation (default / float16 / bfloat16 / float32).
- New `device` option (default / cpu) on the four GGUF CLIP loaders, as on the stock ones.
- Experimental `dynamic_vram` option on Unet Loader (GGUF/Advanced): the GGUF weights become ComfyUI `QuantizedTensor`s with a `GGUFNextLayout` layout (`dynamic.py`), so ComfyUI's dynamic VRAM loader (comfy-aimdo) pages them itself. The layout dequantizes with the same kernels and precision as the regular path, the compute dtype is the one the regular path gets, and a LoRA is applied with the regular path's fp32 math, so the image is bit for bit the same: checked on Qwen-Image 2.1 Q4_K_M and on Anima Q4_K_M with and without a LoRA and with TorchCompileModel. Qwen-Image 2.1 Q4_K_M at 1024², 8 steps on 4 GB: 45 s of sampling instead of 48 s. When ComfyUI asks for a non-dynamic copy (TorchCompileModel), the model is rebuilt on the regular path. Text encoders still use the regular path. The approach follows Nif00/ComfyUI-GGUF.
- The loader reserves VRAM for dequantizing the largest weight (measured per quant type: 4 to 13.5 bytes per element, not the 2 bytes of the output that ComfyUI budgets), through the model's `memory_required`. Meant for the 4 GB OOM on Ideogram 4 / Qwen-Image 2.1 from the benchmark, which no longer reproduced on ComfyUI 0.46.4.
- The GGUF file path is passed to ComfyUI (`comfy.storage.annotate_state_dict`), so its storage policy and dynamic VRAM see the real file instead of `paths=[]`.
- `comfy.ops.cast_bias_weight` called on a GGUF layer with unquantized weights (F32 norms) returns plain tensors: ComfyUI's fused kernels under `torch.compile` (`rms_rope_split_half` in Anima) rejected the `GGMLTensor` subclass.
- `compile_dequant` compiles BF16 weights. The kernels got the `GGMLTensor` subclass, on which `view(dtype)` fails under `torch.compile`, so BF16 fell back to eager with a warning (the kernel test passed plain tensors and missed it). After such a fallback, turning `compile_dequant` off in the same session gave a slightly different image than a fresh ComfyUI (Anima Q4_K_M: up to 17/255 per pixel); now it is the same. The kernels get a plain tensor; eager results are unchanged.

### Code and tests
- The RAM / VRAM helpers (mmap policy, dequantization reserve, file path annotation) moved from `nodes.py` to `memory.py`; the regular and dynamic loaders share their file reading, dtype options and model detection.
- `tests/test_nodes.py`: every node input matches a parameter of the node's function and the new inputs are optional (saved workflows keep working); the dtype, mmap and device options reach ComfyUI; the dynamic path falls back to the regular one and rebuilds it with the same options; its LoRA math matches ComfyUI's in fp32 (and differs from the bf16 math it replaces); unquantized GGUF layers hand plain tensors to ComfyUI's cast; bare quantized parameters are dequantized; the VRAM reserve per quant type, ConvRot included.
- `tests/test_ops.py`: `compile_dequant` on GGUF layer weights (BF16, Q8_0, Q4_K, Q6_K): no type falls back to eager, fp32 results are bit for bit the eager ones.

### Tools
- `lcpp.patch` is ported from llama.cpp `b3962` to `v1.1.0`. The image archs and their quantization rules are the same: on a cut-down Anima (`cosmos`) every tensor gets the same type as with the old patch in Q4_0, Q5_0, Q3_K_M, Q4_K_S, Q4_K_M, Q5_K_M and Q8_0, as does the same file written as `comfy_dit` in Q4_0 and Q4_K_M; small SD3 and Wan files keep their 3-dim `pos_embed` / `modulation` tensors; the results load with `gguf_sd_loader`. llama.cpp's `--tensor-type PATTERN=TYPE` and `--tensor-type-file` now work for image models and win over the patch's rules (for example `--tensor-type "mlp\.layer2=q4_0"` keeps the Anima MLP down projection at Q4_0 instead of Q4_1, as asked in [Discussion 1](https://github.com/Zrn59/ComfyUI-GGUF-Next/discussions/1)); `--pure` turns the rules off. IQ3_XS is refused like the other IQ file types. `tools/README.md` has the new build steps.
- **0-element tensors preserved**: the patch now skips `GGML_ASSERT(ne>0)` for empty tensors (e.g. Qwen-Image-Edit-2511's `__index_timestep_zero__` with shape `[0,1,1,1]`). `gguf_tensor_info.n_dims` stores the original dimension count through read/write/quantize. `gguf_add_tensor_ex` / `gguf_get_tensor_ndims` API preserves it in `llama-quantize`. The tensor survives quantization with its full shape intact so ComfyUI detects the pipeline correctly.

## Next 0.1.2

Fixes for models and formats of other GGUF packs (molbal, leejet, Nif00). Checked on an RTX 3050 Laptop 4 GB with Linux and CUDA only.

- Quantized tensors outside GGML layers are dequantized after loading. ComfyUI's dynamic VRAM loader assigns state-dict tensors instead of copying them, so a bare parameter such as Fibo2's `perceiver.latent_queries` stored as BF16 stayed as raw bytes and failed with `normalized_shape=[3584] ... got input of size [1, 320, 7168]` (molbal's Fibo2 GGUFs).
- molbal's ConvRot formats load (`comfy.gguf.quant.*` metadata). Before, their integer codes were used as weights and the scales were dropped, which gave noise. Each weight and its scales become one quantized tensor, decoded and rotated back on use:
  - Q8_CR (`int8_tensorwise`): the same as comfy_kitchen's reference up to fp32 rounding (bit for bit on the test machine's CPU);
  - Q4_CR and Q4_CR_L (`int4_cr`, w4a4 / w4a8): the same as comfy_kitchen's decoder given the same scales, up to fp32 rounding; the F16 scales are kept as F16 (molbal rounds them to BF16);
  - Q1_CR_XL (`int1_cr`): sign bits times group scales;
  - U16G mixes Q8_CR with Q4_0 and loads as both.
  They run through dequantization, not the INT8/INT4 matmul kernels of molbal's pack. Retired Q4_PT files stop with an error.
- Tokenizer blobs stored as I8 (`tokenizer_json`, `spiece_model`, `tekken_model`, e.g. molbal's MiniMax Music 3 encoder) are passed to ComfyUI as uint8 bytes.
- Qwen3.5 text encoders in llama.cpp layout (Unsloth Qwen3.5 GGUFs) load, ported from leejet/ComfyUI-GGUF: tensor names, the w+1 norms, `A_log`, the linear-attention head order and the conv1d shape. The mmproj is optional. Checked with Unsloth's Qwen3.5-9B Q4_K_M as the MOSS-Image encoder and Qwen3.5-0.8B Q4_K_M in text generation.
- Gemma 4 text encoders in llama.cpp layout (Unsloth gemma-4 GGUFs) load. Tensor names follow molbal/ComfyUI-GGUF; the tokenizer.json is rebuilt from the GGUF vocab with the normalizer, pre-tokenizer and byte fallback of Gemma 4's official tokenizer. Checked with Unsloth's gemma-4-E2B-it Q4_K_M in text generation.
- `comfy.ops.cast_bias_weight` / `CastBiasWeightContext` called directly on a GGUF layer returns the dequantized weight. Model code that reads weights this way (Qwen3.5's linear-attention decode step, the logits of an untied `lm_head` in text generation) got raw quant blocks and failed with `gated_delta_decode_deferred: shape mismatch`.
- A Qwen3-VL text encoder without its mmproj loads for text-only use (Krea 2, FLUX.3 klein, Ideogram 4 prompts) instead of stopping: two placeholder visual tensors let ComfyUI detect it, as in molbal/ComfyUI-GGUF. Image inputs need the mmproj.

## Next 0.1.1

Fixes for the problems the [benchmark](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark) found in 0.1.0.

- The Mistral 3 / Ministral-3 text encoder (ERNIE-Image) loads again on ComfyUI 0.42 and newer. The tekken tokenizer rebuilt from GGUF metadata now sets `default_num_special_tokens`, which ComfyUI's own tekken parser requires (`KeyError: 'default_num_special_tokens'`).
- A model bigger than free RAM on a slow disk is copied into RAM and swap, as upstream does, when `comfy.storage.fast_storage()` reports the disk as slow and RAM plus free swap can hold the model. Re-reading the mmap from an HDD on every step made such models 2–3× slower than upstream. An unknown disk type (for example btrfs) keeps the RAM-only rule; `GGUF_RELEASE_MMAP=1` / `0` still forces either way. Applies to Unet Loader (GGUF).
- `compile_dequant` no longer compiles F8_E4M3: it is a single cast, and Triton cannot compile fp8e4nv on RTX 30xx, which failed `test_compile_path` on gguf master.
- Tests for the slow-disk policy and the tekken fix (25 cases).
- README: results of the benchmark and the problems it found.
- `tests/test_dequant.py` compares the kernels with the gguf-py reference exactly instead of within a 1e-5 tolerance. Passes on CUDA with gguf 0.13.0 and 0.19.0.
- README and docs say precisely what is checked: 24 types against the gguf-py 0.19 reference, 26 quantized types out of 35 storage types, and bit-identical output in the comparisons that were actually run (Anima, Qwen2.5-VL-7B).

## Next 0.1.0 (fork of city96/ComfyUI-GGUF @ 6ea2651)

### Dequantization (`dequant.py`)
- Native torch kernels for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3 and Q8_K. These used to fall back to numpy on the CPU or weren't supported at all. Types the installed gguf-py doesn't know are skipped.
- All kernels are checked bit for bit against the gguf-py reference (`tests/test_dequant.py`). The tests run against gguf 0.13.0, 0.17.1, 0.19.0 and llama.cpp master.
- Shift and lookup tensors are cached per device, which removes a blocking host→device copy from every dequant call.
- IQ4_NL / IQ4_XS look values up by direct indexing instead of `expand` + `gather`.
- Optional `torch.compile` of the block dequant functions (`compile_dequant` on the advanced loader, or `GGUF_COMPILE_DEQUANT=1`). The first call per device runs eagerly to build the lookup tables, and a type whose compile fails falls back to eager for good. Only the block count is dynamic: with `dynamic=True`, inductor in torch 2.11 miscompiles Q2_K, Q3_K, Q6_K, TQ1_0 and TQ2_0. fp32 output is bit-identical to eager; fp16/bf16 output can differ in the last bit.
- Integer tensor types (I8/I16/I32/I64) and F64 are handled as native torch dtypes.
- Removed the unused Q8_1 type: gguf-py lists an outdated block size for it, and it never appears in model files.

### Layers (`ops.py`)
- New GGML layer types: Conv1d, Conv3d (including `autopad`), ConvTranspose1d/2d and RMSNorm.
- While a model loads (the `dequant_on_copy()` context), a quantized source in `copy_` into a regular parameter or buffer is dequantized instead of having its raw blocks copied. The hook is removed after loading, so it adds no inference overhead and doesn't affect `torch.compile`.
- A quantized `Embedding` gathers only the looked-up rows from the quantized data, and `host_rows` is supported. The result is bit-identical to the full-table path for every `out_dtype` / `dequant_dtype`, dtype included.
- A large plain `Embedding` table (64k rows or more, e.g. a token embedding kept in fp16) that stays on the host copies only the looked-up rows to the GPU, instead of the whole table on every call. For the Gemma 4 encoder of LTX-2.5 that is 1.9 GB less to move per prompt. Bit-identical to the full-table path.
- Uses `comfy.model_management.cast_to`, because `comfy.ops.cast_to` is deprecated upstream.

- `torch.compile` of a whole GGUF model (TorchCompileModel) keeps working. There's a regression test for it.

### Nodes (`nodes.py`)
- `compile_dequant` option on the advanced UNet loader.
- A startup warning when another GGUF node pack with the same node IDs is installed.
- A model bigger than free RAM is no longer copied out of the file mmap on first load (upstream does this for every model). The copy could only go to swap: LTX-2.5 Q4_K_M (15.7 GB) on 15 GB RAM takes 114–129 s for the whole 8-step sampling instead of 547–580 s, with the same 2.3 GB in VRAM (the benchmark measured 129–229 s against 435–482 s). `GGUF_RELEASE_MMAP=1` / `0` forces either behaviour. Output is unchanged.

### Loading (`loader.py`)
- Any diffusion `general.architecture` is accepted, with a warning when it's unknown, and ComfyUI's model detection decides. Text encoder GGUFs loaded in the UNet loader now get a clear error message.
- sd.cpp files that fail the architecture fingerprint go to ComfyUI's detection instead of raising.
- Text encoders:
  - New: `gemma2`, `qwen2`, `mistral3`.
  - Qwen3-VL `mmproj` mapping, with a key layout that depends on the variant (4B/8B HF-style vs. 32B flat).
  - Files with ComfyUI tensor names (e.g. Gemma 4 for LTX-2.5) and raw quantized CLIP/T5 dumps without an arch are passed through.
- Q/K un-permute takes `head_count` / `head_count_kv` from the metadata.
- The tekken tokenizer is rebuilt for any 131072-vocab Mistral, which includes Ministral 3 3B.
- The Gemma sentencepiece rebuild is shared between Gemma 2 and Gemma 3.
- `mmproj` lookup: `.Q4_K_M`-style suffixes are stripped. If the names don't match but the folder holds only one `mmproj` with the right projector type, that one is used.
- All quantized 1D tensors are dequantized on load, not just BF16 ones.
- Metadata extraction handles every scalar GGUF type.
- `extra` now also returns `compat` and `qtypes`.

### Tools
- `convert.py` gains about 20 architecture fingerprints (Flux 2/3, Chroma, HiDream-O1, Qwen-Image 1/2.1, LTX-AV, MiniMax H3, Krea 2, Ideogram 4, Mochi, PixArt, HunyuanDiT, Kandinsky 5, Omnigen2, Boogu, MOSS-Image, ACE-Step, Ernie-Image).
- New `--arch` override for models it doesn't recognize.
- Bare non-`.weight`/`.bias` tensors are always written in F32.

- `lcpp.patch` is regenerated against llama.cpp `b3962` and adds 19 image archs, including a generic `comfy_dit`. They share one rule set that keeps embedders, I/O projections and modulation tables in high precision. The patch builds cleanly, and an end-to-end convert → Q4_K_M → load run was tested.
- LTX-2 (AV) checkpoints are written as `ltxv`, so the existing LTXV quantization rules apply to them.

### Packaging, license, tests
- `NOTICE` and `THIRD_PARTY_NOTICES.md` added (Apache-2.0 attribution for upstream and leejet, MIT notice for the gguf-py / ggml-derived kernels and the llama.cpp patch). Modified files say so in their header.
- `requirements.txt` stays minimal and unpinned, with lower bounds only, so it never upgrades or downgrades packages in an existing ComfyUI environment.
- pytest support (`conftest.py`, `pytest.ini`) and a GitHub Actions workflow: kernel tests on Python 3.10 and 3.12 with gguf 0.13.0 and the latest gguf, plus integration tests against ComfyUI master with the compile path on. CI also checks that `requirements.txt` changes no installed package.
- `tests/test_loader.py`: synthetic GGUFs for the llama.cpp → HF key maps, the Q/K un-permute, Gemma norms, ComfyUI-layout passthrough, unknown archs, tensor kinds, `mmproj` lookup and `convert.py` fingerprints.
- README rewritten, with a Russian translation (`README.ru.md`) and paired docs pages in `docs/` and `docs/en/`.
- README shows the checks on real files: Anima generated with city96 and GGUF-Next (bit-identical), six GGUF files loaded with city96, leejet, Nif00, molbal, ChrisColeTech and GGUF-Next, and LTX-2.5 / MiniMax H3 videos made from GGUF files only. Images and videos are in `docs/`.

### Fixes carried over from leejet/ComfyUI-GGUF
- Qwen3-VL mmproj mapping and the Ideogram4 / Krea2 / MiniMax / Qwen-Image 2.1 fingerprints.
