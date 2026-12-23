# Tests

**English** · [Русский](../testing.md)

```bash
pip install pytest
python -m pytest
```

With no environment variables only the CPU kernel tests run. The rest is enabled like this:

| Variable | What it adds |
| --- | --- |
| `GGUF_TEST_DEVICE=cuda` | kernels on the GPU |
| `GGUF_TEST_COMPILE=1` | the `torch.compile` path: every type, every output dtype, two tensor sizes |
| `COMFYUI_PATH=/path/to/ComfyUI` | layer and loader tests, `torch.compile` of a whole model, the interface checks, other packs' calls, the ComfyUI contract, the bit-for-bit comparison with 0.1.3 (needs the git history) |

Everything at once:

```bash
GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1 COMFYUI_PATH=~/ComfyUI python -m pytest
```

## What is checked

- `tests/test_dequant.py`: every kernel that the installed gguf-py has a numpy reference for, with exact equality (NaN matches NaN). Q8_K has no reference, and Q1_0 has one only in master gguf-py, so both also have their own tests. fp16/bf16 output. Compiled kernels against the regular ones. A table dequantized a few rows at a time (large token embeddings at load) has the same bytes as one dequantized whole. On CUDA (`GGUF_TEST_DEVICE=cuda`): the compiled exact tier against the eager kernels, bit for bit, for every type with its cast fused; it stays out while `torch.compile` traces, with `compile_dequant` and on the CPU; a type that fails to compile falls back, and three such types turn the tier off.
- `tests/test_ops.py`: quantized `copy_` into a plain parameter at load. Embedding row gather matches the full table bit for bit for every `out_dtype` and `dequant_dtype`, and so does the host-side gather for a large plain table (GPU only). Linear and Conv3d. `torch.compile` of a model built from GGML layers.
- `tests/test_lora_kernels.py` (GPU with Triton): the fused LoRA tail against ComfyUI's expression, bit for bit, for fp16, bf16 and fp32 weights. `calculate_weight` against `comfy.lora.calculate_weight` on plain LoRAs, alone and stacked, and on every patch that must take ComfyUI's path: DoRA, a LoCon mid weight, offsets, `strength_model`, functions, diff and set patches, `patch_dtype`, non-contiguous and CPU weights, a failing matmul. While `torch.compile` traces, only ComfyUI's ops run; a kernel that fails after passing its check falls back.
- `tests/test_interface.py`: the six nodes are loaded through ComfyUI's own custom-node loader (in a separate process, `tests/comfy_probe.py`) and compared with the snapshots in `tests/compat/` of every released interface: city96 at the fork point and GGUF-Next 0.1.0 to 0.1.3. Same ids, display names, category, outputs; inputs in the same order with the same types, options and defaults; function parameters in the same positions; nothing added to the six nodes. The only other nodes allowed are the three 0.2 adds (GGUF Legacy Processing, GGUF Backend Options, GGUF Inspect). Widget values saved by every era land on the same inputs, positionally and with the frontend's named restore.
- `tests/test_interface_rules.py` (no ComfyUI needed): every kind of breaking change is caught, and the model of the frontend's widget restore matches what the real frontend 1.59.6 did with workflows saved in every era's format (`tests/compat/README.md`).
- `tests/test_facades.py`: the pack installed as a drop-in `ComfyUI-GGUF`, and the calls that ComfyUI-MultiGPU, ComfyUI-KJNodes, ComfyUI-Trellis2-GGUF, the image metadata extension and WanVideoWrapper make into its modules still work.
- `tests/test_comfy_contract.py`: every ComfyUI function and method the pack calls or overrides, with the parameter positions it relies on. Every `GGUFModelPatcher` override accepts all the parameters ComfyUI's method takes (0.1.3's `patch_weight_to_device` did not take `return_weight`, so saving a GGUF model failed; fixed in 0.2).
- `tests/test_classic.py`: the classic path's RAM handling and model saving and merging (0.2).
  - The heap trim. The mmap release copies on the host, keeps a weight's type and shape, and does nothing where 0.1.3's round trip did nothing.
  - Only tensors that view the file are recorded for restore on unload. On CUDA, unloading re-points them to the file, for a whole model and for one layer at a time, and leaves weights ComfyUI restores from its backups alone.
  - Saving a GGUF model with a LoRA through safetensors gives the dequantized, patched weights; the VRAM estimate's `temp.weight` entry stays out. Merging two GGUF models gives the same output as merging their dequantized weights by hand. The merge's conversion survives ComfyUI's cast to fp32, fp16 and bf16.
  - A text encoder loaded partly onto the GPU gets the parameters and buffers of its modules without weight casting onto the GPU too (diffusion models keep the patcher's own placement).
  - GGUF weights are never pinned. A large embedding table is not allocated before its weights load. The `cast_bias_weight` wrapper passes every call on as made. The duplicate-install warning needs another pack to register the GGUF node ids (ComfyUI-MultiGPU doesn't).
- `tests/test_options.py`: per-model options and GGUF Legacy Processing (0.2, exceptions E1, E2, E3 and E5).
  - A model computes with its own loader's `dequant_dtype`, whatever a later loader left in the class attribute; through the Legacy node it computes with that last value, as in 0.1.3. The dtype options reach only Linear layers, as in 0.1.3.
  - `compile_dequant` is per model and means fp32 math with one rounding; through the Legacy node 0.1.3's process-wide switch decides.
  - The Legacy node's interface; its clone has a patch identity of its own, so ComfyUI loads it anew; models and text encoders that aren't GGUF pass through unchanged.
  - The divergence warning fires once per model and setting, exactly when a model's own option differs from the value 0.1.3 would have used, and never through the Legacy node. It checks again each time ComfyUI hands out a model that stayed loaded while another loader ran.
  - A hook (scheduled) LoRA changes a quantized weight like a regular LoRA, also when ComfyUI replays it from its hook cache, and is gone after unpatching; through the Legacy node it has no effect, as in 0.1.3.
- `tests/test_backend.py`: GGUF Backend Options and GGUF Inspect (0.2).
  - With every option off, a model through Backend Options computes bit for bit as without it; models that aren't GGUF pass through; a text encoder gets no VRAM reserve; GGUF Legacy Processing wins over the node.
  - `precise_dequant` gives every layer type the `compile_dequant` tier (float32 math, one rounding) and overrides the loader's `dequant_dtype` and `patch_dtype`; a patched weight is patched in float32 and rounded once, bit for bit, which keeps a LoRA below bf16's resolution that rounding the weight first loses in part.
  - `lora_mode` bypass: stacked plain LoRAs, and LoRAs with offsets on the rows or the input columns of a fused weight, give the exact path's result within float32 rounding (float32) or a few bf16 ulps (bf16), without patching the weight; a weight with a diff or DoRA patch takes all its patches exactly, bit for bit; which patches qualify (`side_terms`); the side path under `torch.compile` (`GGUF_TEST_COMPILE=1`).
  - `lora_vram_reserve`: the reserve for plain and other patches, less the dequantization reserve, without the bypassed weights; the sampling wrapper is added once, removed when the option goes off, and adds the reserve to `memory_required` only while that model samples, never through the Legacy node.
  - GGUF Inspect's report for a plain, a patched, a Backend Options and a Legacy model, and for a model from another loader; on CUDA (`GGUF_TEST_DEVICE=cuda`) its kernel line per type before and after the first dequantization.
- `tests/test_int8.py`: INT8 compute. The loader turns it on, options that ask for float math turn it off, and it says nothing on hardware that can't. On a CUDA GPU: the kernel's codes against the same steps in plain torch for every decoder, layer outputs close to the bf16 path, the cached row scales, an offloaded weight, a LoRA beside the layer, ConvRot codes used as they are, a kernel failing in the middle of a run. On the CPU: outputs close to float32 with tokens of very different size, the kept weight, the RAM limit. The check of a layer and `int8_max_error`. Anywhere: the calls that must compute bit for bit as without the option.
- `tests/test_int8_devices.py`: INT8 away from an NVIDIA GPU with Triton. The Metal kernels' own source, of dequantization and of INT8, compiled as C++ (`tests/msl_on_cpu.py`) and compared with plain torch; on a Mac the same through Metal. A machine without Triton, or with one that fails. Which AMD GPUs qualify, layers through comfy_kitchen's real code for AMD with its compiled kernels replaced (and no fp32 product on RDNA4), and the Triton kernels compiled for two AMD chips. The speed check of `auto`.
- `tests/test_prefetch.py`: offloaded weights read ahead: on a CUDA GPU every layer gets its own bytes in any order through two buffers, and computes the same bits as without them, in INT8 and in float; which models use it; the buffers are given back after sampling, also when it is interrupted. Running out of memory: a kernel is tried again, isn't turned off for the session, and a LoRA whose product doesn't fit is applied in pieces.
- `tests/test_dynamic.py`: the dynamic VRAM path (0.2). Every GGUF tensor it hands to ComfyUI that views the file unchanged is marked as a file slice, and ComfyUI's own reader reads exactly its bytes back from the file, raw quantized blocks and layout parameters included; copies and partial views are not marked.
- `tests/test_arch.py`: the architecture registry (`gguf_next/arch/`) keeps 0.1.3's architecture lists, and `tools/convert.py` still runs as a script. A tiny GPT-OSS in llama.cpp's layout loads into ComfyUI's own GPT-OSS model with no missing or unexpected keys and runs, its split gate/up experts and biases put back together, its tokenizer rebuilt (vocab, merges, special tokens, the o200k pre-tokenizer). Gemma 4's vision tower from llama.cpp's `mmproj` gets exactly the names of ComfyUI's tower, the patch embedding back in its linear layout bit for bit, the audio tower left out. An `mmproj` found only by being alone in its folder must also fit the encoder's width.
- `tests/test_tools.py`: the tools (0.2). No ComfyUI needed except for the loading test.
  - `tools/lcpp.patch` is what `tools/lcpp_patch.py` writes from `tools/lcpp.patch.in` and the architecture table (`gguf_next/arch/lcpp.py`), byte for byte, also from a CRLF checkout. The table holds exactly the architectures `tools/convert.py` writes, and the loader accepts them all. An architecture added to the table lands in every list of the patch, with valid hunk headers.
  - `tools/convert.py`, which reads and writes one tensor at a time, writes the same bytes as the converter of 0.2 M11, kept in `tests/reference/convert_m11.py`. Synthetic models cover its rules: bf16 with NaN payloads, infinities, subnormals and signed zeros, f32, f16, fp8 and int64 tensors; 1-D, small and bare tensors; high-precision and ignored keys; the prefixes it strips; SDXL's rearranged conv weights; `.safetensors` and `.pt` files, zip and legacy. Its bf16 copy matches gguf-py's conversion bit for bit; a failed conversion leaves no file.
  - A tensor with more than 4 dimensions is written as 4 with its shape in the metadata. The file loads exactly as the old converter's file after the old `fix_5d_tensors.py`, and the new `fix_5d_tensors.py` gives the same from an old raw file (ComfyUI needed).
- `tests/test_moe.py`: the GGUF `MoEExperts` op against ComfyUI's own, bit for bit, on tiny GPT-OSS and Ming-Image expert blocks with the same routing; llama.cpp's split gate/up bank; a patch on a bank through the GGUF patcher; the VRAM estimate of one expert; the loaders' clean-up of tensors outside a layer's own parameters.
- `tests/test_compare.py`: the current code against 0.1.3, bit for bit, through `bench/compare.py` (next section): CPU, plus CUDA with `GGUF_TEST_DEVICE=cuda`. Skipped in a shallow clone.
- `tests/test_loader.py`: synthetic GGUFs. llama.cpp → HF names for llama, mistral3, qwen2, qwen3 and gemma2. Q/K un-permute with the head counts from the metadata. Gemma norm fix. Files with ComfyUI names. Unknown archs. Tensor kinds. `mmproj` lookup. A Qwen2.5-VL encoder without its `mmproj` raises an error naming the file and its folder when an image reaches ComfyUI's vision tower, and runs text as before. `convert.py` fingerprints don't shadow each other. A split model loads like the unsplit file. The metadata helpers give the same values from this pack's reader and from gguf-py's. A text encoder is opened once.
- `tests/test_format.py` (no ComfyUI needed): the GGUF reader (`gguf_next/format`).
  - ggml's type table, the IQ grids and the sign table equal the installed gguf-py's.
  - Every field and tensor equals what gguf-py's reader gives, on hand-built files (every value type, empty and nested arrays, 0-D and 5-D tensors, alignment 64) and on a file gguf-py writes.
  - Split models.
  - 21 kinds of damaged or unsupported file, each with its own error; headers that ask for millions of strings.
  - 3,000 randomly damaged headers: each either reads or raises `GGUFError`, within a time and RAM limit.
  - A dropped reader is freed at once, so a file's memory map lives exactly as long as its tensors.

CI (`.github/workflows/tests.yml`) runs the kernels on Python 3.10 and 3.12 with `gguf` 0.13.0, the latest release and llama.cpp master, and the integration tests with `GGUF_TEST_COMPILE=1` against ComfyUI v0.3.68 and v0.46.4 (the two ends of the supported range) and master, plus a Windows job (CPU, ComfyUI v0.46.4) and a macOS job for the Metal kernels. It also checks that `pip install -r requirements.txt` changes no installed package.

## Comparison with 0.1.3

`bench/` holds the comparators that the 0.2 rewrite is checked with (`PLAN.md`, milestone M2). 0.1.3 (`310ad73`) is extracted from git into `.cache/baseline/310ad73`. 0.1.3 and the current code run every scenario in a fresh interpreter of its own, so a result does not depend on what ran before it in the same process. Tensors are compared as integers, so NaN payloads and signed zeros count.

```bash
COMFYUI_PATH=~/ComfyUI python bench/compare.py
```

```bash
python bench/compare.py --comfy ~/ComfyUI --determinism
```

```bash
python bench/compare.py --comfy ~/ComfyUI --scenarios real_files --real all
```

```bash
python bench/e2e.py --comfy ~/ComfyUI
```

The first runs every scenario below except `real_files` on the CPU, and on CUDA when there is a GPU. `--determinism` runs 0.1.3 twice first. `--real all` takes every GGUF under the ComfyUI `models` folder (or `--real a.gguf,b.gguf`). The last one runs whole generations (below).

| Scenario | What both sides run |
| --- | --- |
| `kernels` | every quantized type on sane, random and special blocks (subnormal, Inf and NaN scales), with dequant and output dtypes native, fp16, bf16 and fp32 |
| `state_dicts` | synthetic GGUFs: diffusion layouts, prefixes, stable-diffusion.cpp names, unknown archs, 5-D tensors, ConvRot, every text-encoder family with vision towers and `mmproj`. Keys, shapes, types, the bytes of every tensor, dequantized values with their shape, tokenizers, metadata |
| `real_files` | the same for local files; dequantized values for the first three tensors of each type |
| `layers` | Linear, Conv1d/2d/3d, ConvTranspose, norms and embeddings in fp32, bf16 and fp16, every `dequant_dtype` |
| `lora` | LoRA, LoHa, LoKr, DoRA, OFT, BOFT, GLoRA, diff, set, offset keys; strengths 0, −1 and 2.5; two LoRAs stacked; every `patch_dtype`; `patch_on_device`; partial loads (layers past the VRAM budget, or all of them, offloaded) |
| `compile` | `torch.compile` of a GGUF model and `compile_dequant` on it, with the distance to fp32; `torch.compile` of a GGUF model with a LoRA, whose math is traced too |
| `compile_kernels` | `compile_dequant` on every quantized type, normal and special blocks |
| `interop` | hook LoRAs, ModelMerge (what each key hands to the merge, and a real merge of two GGUF models), model saving, the dtype leak between loaders: what 0.1.3 does, recorded. The hook LoRAs run through the Legacy node on a side that has it; 0.2's default goes under `hooks_0.2` |
| `nodes` | the six nodes called with every option value on the synthetic files, with ComfyUI's model builders replaced by recorders: the state dicts, CLIP type and model options each node hands to ComfyUI, and the model it gets back (patcher, options, model size, VRAM reserve, layers) |
| `options` | the loaders in orders where 0.1.3 lets one loader's options reach another model: an Advanced loader's `dequant_dtype` under a later plain loader, a text encoder under a later Advanced loader, `compile_dequant` under a later plain loader. Every GGUF Linear layer of each model on a fixed input. 0.1.3's result is recorded under the case's name (on a side with the Legacy node, through it), 0.2's default under `0.2/` |

Outputs of 0.1.3 are cached per environment (Python, torch, CUDA, GPU, gguf, ComfyUI version, scenario code) under `.cache/compare`, so only the first run pays for both sides. The exit status is 1 on any difference; the report is `.cache/compare/report.json`.

Differences made on purpose are listed in `INTENDED` in `bench/compare.py`, by tensor name or result path, each with its reason. They are reported as intended and don't fail the comparison; any other difference still does. Only two kinds qualify: where 0.1.3 raised an error, so there was no output to keep, and the documented exceptions. Since 0.2's M5 these are model saving and merging in `interop`, which failed in 0.1.3. Since M6 they are also the new defaults of exceptions E1, E2 and E3: hook LoRAs on quantized weights (`hooks_0.2` in `interop`) and per-model options (`0.2/` in `options`). The same cases through GGUF Legacy Processing are recorded under 0.1.3's own names and must be identical.

Every process of both comparators, ComfyUI servers included, gets its own empty `TORCHINDUCTOR_CACHE_DIR`, `TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO=0` and `TORCHINDUCTOR_DETERMINISTIC=1` (`PINNED_ENV` in `bench/common.py`). Without them the output of `torch.compile` depends on more than the code. A shared cache replays what earlier processes compiled. A shape profile left by an earlier process turns static compiles dynamic. With an empty cache, inductor picks some kernels by timing them on the GPU. On Anima, two such picks gave TorchCompileModel latents up to 1.37 apart.

`bench/e2e.py` starts a throwaway ComfyUI server for each side and configuration (`--base-directory` under `.cache/e2e`, only this pack and a helper pack in `custom_nodes`, the models of your ComfyUI through `extra_model_paths`, `--cache-classic`, because ComfyUI's default RAM-pressure cache re-runs nodes depending on how much RAM other programs leave free). It queues real workflows with every widget value set, as the frontend sends them, all on Anima Q4_K_M at 512×512:

- `default` (`--reserve-vram 0`, so the model loads fully with a margin): cfg 1; cfg 4 (cond and uncond in one batch); a LoRA; CLIPLoader (GGUF) on a `.safetensors` text encoder; the Advanced loader with `dequant_dtype=target`, with `model_dtype` float16 and bfloat16, and with `dynamic_vram`, without and with a LoRA;
- `partial` (`--reserve-vram 2.5`): the model loads partially, without and with a LoRA;
- `compile`: TorchCompileModel, then `compile_dequant` (in their own server: in 0.1.3 the switch is process-wide);
- `legacy`: a LoRA job and a `compile_dequant` job whose models pass through GGUF Legacy Processing (v0.1.3) on a side that has the node; 0.1.3 runs the same workflows without it. The images and the decisions must be identical.

The `compile_dequant` job of `compile` is the one intended difference (`INTENDED` in `bench/e2e.py`, exception E5): its latent may differ from 0.1.3's, its status, outputs' shapes and decisions may not.

The saved latents and conditionings are compared bit for bit, and so are the memory decisions: the batch shape of every model call, full loads with their size, partial loads, dynamic VRAM staging, unloads, and every weight patch ComfyUI failed to apply. ComfyUI logs a LoRA whose math ran out of VRAM (`ERROR lora <key> ...`) and leaves that layer without it, so the image changes while the job reports success. 0.1.3 runs twice first. If a job's outputs differ between the two runs, the job is reported as non-deterministic and its values are not compared. Its status, the names, dtypes and shapes of its outputs, and its decisions are still compared. Decisions that differ between the two runs are not held against the candidate. A job that fails in 0.1.3 must fail the same way. It needs `anima-turbo-v1.1-Q4_K_M.gguf`, `miaomiaoHarem_anima15_txt.safetensors` and `anima-turbo-lora-v0.2.safetensors`, takes about 7 minutes on an RTX 3050 Laptop the first time (0.1.3 twice and the candidate) and about 3 minutes after that, and passes further flags to ComfyUI (`--flags=--disable-dynamic-vram`).

The comparators were themselves tested with 29 deliberate changes to a copy of the pack (`bench/mutants.py`, 2 to 3 hours for all of them; `PLAN.md`, M2). Every change that alters what a user gets must be flagged, and an unchanged copy must not be. All 26 such changes were flagged: 19 in the first round, and the other 7 once the gaps that round exposed were closed. Of the 3 controls (no change, a changed comment, the same operation written differently), only the unchanged copy was ever flagged. That happened twice, both times because of the environment, which is now pinned (ComfyUI's RAM-pressure cache, the `torch.compile` caches).

## Benchmarks against 0.1.3

`bench/run.py` measures speed and memory (`PLAN.md`, milestone M3 and §6). Two sides, by default 0.1.3 extracted from git (A) and this checkout (B), run the same suite in ABBA order over several rounds: A then B in round 1, B then A in round 2, and so on. Slow drift (temperature, page cache, other programs) then cancels out in each round's B/A ratio. The report gives each side's median and the B/A ratio with a bootstrap 95% confidence interval over the rounds. A difference counts only when the interval excludes 1 and the effect reaches both the noise floor and the round-to-round spread of either side. The floors: 2% for CUDA micro and layer cases and 512² jobs, 5% for CPU micro cases, 1% for 1024² and video jobs, 2% for memory, 10% for disk reads. The spread rule is needed with three rounds: the interval then excludes 1 whenever all rounds happen to lean the same way, which 0.1.3 against itself does one time in four. In the M3 runs of 0.1.3 against itself the floors alone gave 12 false verdicts in the server suites, both rules together none.

```bash
python bench/run.py --comfy ~/ComfyUI --suite micro
```

```bash
python bench/run.py --comfy ~/ComfyUI --suite e2e-quick --rounds 3
```

```bash
python bench/run.py --report bench/results/e2e-quick-quiet-20261207-0100.json
```

`--report` recomputes the verdicts from the stored per-round values with the current floors; `--write` stores them in the file.

```bash
python bench/check_suites.py --comfy ~/ComfyUI
```

| Suite | What runs |
| --- | --- |
| `micro` | dequantization of every quantized type: 16M elements on CUDA (median of 20 calls, CUDA events), 8M on the CPU (minimum of 15 calls, one thread per physical core) |
| `layer` | a GGUF Linear forward at Anima's shapes with 1024 and 4096 tokens, Q4_K / Q5_K / Q6_K / Q8_0, with and without a rank-32 LoRA |
| `layer-options` | one side: the same layers (Q4_K, Q8_0) with GGUF Backend Options: without a LoRA (regular, `precise_dequant`) and with one (exact, bypass, `precise_dequant`), the time per call and the error against float32 math on the exactly dequantized weight |
| `load` | GGUF file to state dict (`gguf_clip_loader`, `gguf_sd_loader`) for every local text encoder and two diffusion models, cold (evicted from the page cache) then warm, one process per side and round: time, the process's anonymous RAM at its peak and with the state dict loaded, disk reads |
| `unload` | Qwen-Image 2.1 Q4_K_M kept memory-mapped (`mmap_policy` = `keep mmap`), loaded partly onto the GPU by ComfyUI, unloaded, loaded and unloaded again, one process per side and round: the time of each step and the anonymous RAM it leaves |
| `e2e-quick` | Anima Q4_K_M, 8 steps: 512² and 1024², with and without the turbo LoRA, cfg 4 at 1024² |
| `e2e-qwen` | Qwen-Image 2.1 Q4_K_M at 1024², 8 steps, with and without the viggle LoRA r256 |
| `te` | text encoders from GGUF, load + encode, then encode again: Gemma 4 12B, Qwen3-VL-8B, Qwen3-VL-32B, Qwen3.5-9B (Gemma 4 12B runs out of VRAM on a 4 GB GPU with 0.1.3) |
| `te-cpu` | Gemma 4 12B on the CPU (the loader's `device` option), as it is used on a 4 GB GPU |
| `switch` | Anima and Qwen-Image 2.1 alternately in one session: the time of every switch and the anonymous RAM after it |
| `ltx`, `minimax` | LTX-2.5 22B Q4_K_M (15.7 GB, more than this laptop's RAM) and MiniMax H3 Q4_K (11.4 GB): short template runs from a conditioning that a `prepare` job encodes once |
| `ltx-dyn`, `minimax-dyn` | the same runs through Unet Loader (GGUF/Advanced) with `dynamic_vram` on |
| `s1`, `s1-te` | one side, one round: a profile of sampler steps 3–5 (GPU busy time, kernel time of dequantization and of the LoRA math), and of whole text-encoder prompts on the CPU |
| `s3`, `s3-vram` | one side, one round: the dynamic VRAM path against the classic one, bit for bit, with the batching decisions; `s3-vram` under VRAM pressure (Anima cfg 4 at 1536² and 2048², Qwen-Image 2.1 partly loaded at cfg 1 and 2.5) |
| `options` | one side: Anima Q4_K_M with GGUF Backend Options, 8 steps at 512² and 1024²: the turbo LoRA exact and bypass, `precise_dequant`, `lora_vram_reserve`, each next to its plain variant with the same seed. `bench/quality.py` then decodes the saved latents with the suite's VAE and gives the PSNR between the images of each pair |
| `convert` (`bench/convert_bench.py`, not a `bench/run.py` suite) | `tools/convert.py` against 0.2 M11's converter on one model, each run from a cold page cache in its own process: wall time, peak anonymous and file-backed memory, whether the outputs are byte for byte the same |
| `options-ref`, `options-ref-precise` | one side, one round: the same variants (and `precise_dequant` with the LoRA) next to the same generation computed in float32 (`model_dtype` float32), for `bench/quality.py` |

Each side and round of a server suite gets a fresh ComfyUI server. Only the pack and the bench helper packs are in its `custom_nodes`. The model files are dropped from the page cache first, so its first job is a cold start; repeated jobs use another seed and are warm. Step times, torch's peak VRAM, glibc's heap statistics (in use, free inside the heaps) and, in dynamic VRAM mode, how many weights comfy-aimdo read from their file, copied from its pinned buffers or copied from other memory (a memory map) are recorded inside the server (`bench/perf_nodes`). A 250 ms monitor records GPU memory, clock, temperature and power, the server's RSS, swap and disk reads, and system memory and memory pressure. The server's anonymous memory is reported as RSS anon plus swap: under memory pressure the kernel swaps part of it out, and RSS anon alone then varies by 10–60% between identical runs. The memory decisions are recorded too: batch shapes, full or partial loads, dynamic VRAM staging, failed weight patches (counted on the job's line as `PATCHES FAILED`). Every job's saved latent is compared bit for bit across all runs of both sides: in a run of 0.1.3 against itself this shows which jobs are deterministic across fresh servers, in a real comparison what B changes.

`--state quiet` (the default) refuses to start with less than 10 GiB of RAM available. `--state ram8`, `ram6` and `ram4` (each also with `-noswap`) run the server inside a cgroup memory limit, a smaller machine on the same laptop. Before each server or process the GPU must cool to 60 °C. Every result records the machine state: available RAM, swap, load, AC power, CPU governor, GPU clocks, temperature and other GPU processes.

Results go to `bench/results/*.json`; server logs, monitor time series and outputs to `.cache/bench/`. `bench/check_suites.py` sends every job of every suite through ComfyUI's own `validate_prompt` (node types, inputs, model file names) without running it. The spikes are in `bench/spikes/`: `s4_compat_route.py` checks compiled dequantization with inductor's `emulate_precision_casts` against the eager kernels, and `s5_lora_tail.py` checks a fused LoRA tail against ComfyUI's LoRA math, both bit for bit.

## Manual check for 0.1.0

Before the release, on an RTX 3050 Laptop, torch 2.11, ComfyUI 0.42.1:

- The pytest suite is green on CPU and CUDA, with and without compile, on `gguf` 0.13.0, 0.17.1, 0.19.0 and master. The later benchmark found that on master `test_compile_path` fails on an RTX 3050: master added F8_E4M3, which Triton cannot compile for sm_86. Fixed in 0.1.1: F8_E4M3 is no longer compiled.
- Anima Q4_K_M, full 512×512 generation in separate processes, compared with city96/ComfyUI-GGUF: bit-identical for Unet Loader (GGUF), for Advanced with `dequant_dtype=target` / `patch_dtype=float32`, and with a LoRA. CLIPLoader (GGUF) gives the same image as the stock CLIPLoader.
- `compile_dequant` on every quantized tensor of the Anima file: never further from fp32 than the regular path. The image changes in details, as with ComfyUI's TorchCompileModel on city96.
- A ComfyUI server with the pack in `custom_nodes`: the nodes register in the `bootleg` category, workflows run over the HTTP API, and a warning is printed next to the original ComfyUI-GGUF.
- Six real GGUF files loaded with city96, leejet, Nif00, molbal, ChrisColeTech and GGUF-Next (table in the README). Qwen2.5-VL-7B encoding is bit-identical across city96, leejet, molbal and GGUF-Next.
- LTX-2.5 + Gemma 4 12B (1280×704, 97 frames, two-stage with the latent upscaler) and MiniMax H3 + Qwen3-VL-32B (960×544, 73 frames): full text-to-video generation with sound, all weights from GGUF. Text encoder, transformer and VAE ran in separate processes so that one large model at a time is in RAM.
- `GGUF_RELEASE_MMAP=0` and `1` give the same Anima image, with and without a LoRA, and the same as city96. With `0` the load adds 3 MB of RAM instead of 1.3 GB.
- `pip install -r requirements.txt` in a venv with ComfyUI's requirements added only `gguf` and `protobuf`; `pip check` is clean.

## Exact reference check

The 0.1.0 runs compared the kernels with the gguf-py reference within a 1e-5 tolerance. On 2026-11-25 the check was made exact. It passes on CUDA with `gguf` 0.13.0 and 0.19.0. It has not been re-run against master gguf-py yet, which is the only place Q1_0, Q2_0 and F8_E4M3 have a reference.

## Benchmark

After the release, 2481 jobs were run on the same laptop (RTX 3050 4 GB, 15 GB RAM, NVMe and a 5400 rpm HDD): 22 diffusion models, 10 text-encoder families, GGUF-Next v0.1.0 (`29360ec`) against city96 and nine other packs, 25–28 November 2026, every pack under the same conditions. The goal was to find what GGUF-Next lacks and what to work on next, not to rank the packs. The summary and the problems it found are in the [README](../../README.md#benchmark-against-other-packs-v010).

- Report, harness, the workflow of every job, logs and timings: [Zrn59/ComfyUI-GGUF-Next-benchmark](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark).
- Full package with every image, latent and video: [Hugging Face](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark).
- `bash verify/run_all.sh` in that repository recomputes every table from the raw outputs, with no GPU and no models.

## Check for 0.1.1

On the same RTX 3050 Laptop: the 25 pytest cases pass on CUDA with `GGUF_TEST_COMPILE=1` and ComfyUI 0.42.1, with `gguf` 0.13.0 (torch 2.9.1), 0.17.1, 0.19.0 and master (torch 2.12.1), and on the CPU. The loader tests also pass with the current ComfyUI master. `comfy.storage.fast_storage()` reports the 5400 rpm HDD as slow and the NVMe btrfs partitions as unknown. The two fixes were first checked on real models in the benchmark (suites 17d/17e and 20f); the 0.1.1 code was not rerun on those models.
