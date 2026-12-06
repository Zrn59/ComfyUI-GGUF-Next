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

- `tests/test_dequant.py`: every kernel that the installed gguf-py has a numpy reference for, with exact equality (NaN matches NaN). Q8_K has no reference, and Q1_0 has one only in master gguf-py, so both also have their own tests. fp16/bf16 output. Compiled kernels against the regular ones.
- `tests/test_ops.py`: quantized `copy_` into a plain parameter at load. Embedding row gather matches the full table bit for bit for every `out_dtype` and `dequant_dtype`, and so does the host-side gather for a large plain table (GPU only). Linear and Conv3d. `torch.compile` of a model built from GGML layers.
- `tests/test_interface.py`: the six nodes are loaded through ComfyUI's own custom-node loader (in a separate process, `tests/comfy_probe.py`) and compared with the snapshots in `tests/compat/` of every released interface: city96 at the fork point and GGUF-Next 0.1.0 to 0.1.3. Same ids, display names, category, outputs; inputs in the same order with the same types, options and defaults; function parameters in the same positions; nothing added to the six nodes. Widget values saved by every era land on the same inputs, positionally and with the frontend's named restore.
- `tests/test_interface_rules.py` (no ComfyUI needed): every kind of breaking change is caught, and the model of the frontend's widget restore matches what the real frontend 1.59.6 did with workflows saved in every era's format (`tests/compat/README.md`).
- `tests/test_facades.py`: the pack installed as a drop-in `ComfyUI-GGUF`, and the calls that ComfyUI-MultiGPU, ComfyUI-KJNodes, ComfyUI-Trellis2-GGUF, the image metadata extension and WanVideoWrapper make into its modules still work.
- `tests/test_comfy_contract.py`: every ComfyUI function and method the pack calls or overrides, with the parameter positions it relies on. A known 0.1.3 bug is reported as an expected failure on ComfyUI versions where it bites: `GGUFModelPatcher.patch_weight_to_device` does not take `return_weight`, so saving a GGUF model fails.
- `tests/test_compare.py`: the current code against 0.1.3, bit for bit, through `bench/compare.py` (next section): CPU, plus CUDA with `GGUF_TEST_DEVICE=cuda`. Skipped in a shallow clone.
- `tests/test_loader.py`: synthetic GGUFs. llama.cpp → HF names for llama, mistral3, qwen2, qwen3 and gemma2. Q/K un-permute with the head counts from the metadata. Gemma norm fix. Files with ComfyUI names. Unknown archs. Tensor kinds. `mmproj` lookup. `convert.py` fingerprints don't shadow each other.

CI (`.github/workflows/tests.yml`) runs the kernels on Python 3.10 and 3.12 with `gguf` 0.13.0, the latest release and llama.cpp master, and the integration tests with `GGUF_TEST_COMPILE=1` against ComfyUI v0.3.68 and v0.46.4 (the two ends of the supported range) and master, plus a Windows job (CPU, ComfyUI v0.46.4). It also checks that `pip install -r requirements.txt` changes no installed package.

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
| `compile` | `torch.compile` of a GGUF model and `compile_dequant` on it, with the distance to fp32 |
| `compile_kernels` | `compile_dequant` on every quantized type, normal and special blocks |
| `interop` | hook LoRAs, ModelMerge (what each key hands to the merge, and a real merge of two GGUF models), model saving, the dtype leak between loaders: what 0.1.3 does, recorded |
| `nodes` | the six nodes called with every option value on the synthetic files, with ComfyUI's model builders replaced by recorders: the state dicts, CLIP type and model options each node hands to ComfyUI, and the model it gets back (patcher, options, model size, VRAM reserve, layers) |

Outputs of 0.1.3 are cached per environment (Python, torch, CUDA, GPU, gguf, ComfyUI version, scenario code) under `.cache/compare`, so only the first run pays for both sides. The exit status is 1 on any difference; the report is `.cache/compare/report.json`.

Every process of both comparators, ComfyUI servers included, gets its own empty `TORCHINDUCTOR_CACHE_DIR`, `TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO=0` and `TORCHINDUCTOR_DETERMINISTIC=1` (`PINNED_ENV` in `bench/common.py`). Without them the output of `torch.compile` depends on more than the code. A shared cache replays what earlier processes compiled. A shape profile left by an earlier process turns static compiles dynamic. With an empty cache, inductor picks some kernels by timing them on the GPU. On Anima, two such picks gave TorchCompileModel latents up to 1.37 apart.

`bench/e2e.py` starts a throwaway ComfyUI server for each side and configuration (`--base-directory` under `.cache/e2e`, only this pack and a helper pack in `custom_nodes`, the models of your ComfyUI through `extra_model_paths`, `--cache-classic`, because ComfyUI's default RAM-pressure cache re-runs nodes depending on how much RAM other programs leave free). It queues real workflows with every widget value set, as the frontend sends them, all on Anima Q4_K_M at 512×512:

- `default` (`--reserve-vram 0`, so the model loads fully with a margin): cfg 1; cfg 4 (cond and uncond in one batch); a LoRA; CLIPLoader (GGUF) on a `.safetensors` text encoder; the Advanced loader with `dequant_dtype=target`, with `model_dtype` float16 and bfloat16, and with `dynamic_vram`, without and with a LoRA;
- `partial` (`--reserve-vram 2.5`): the model loads partially, without and with a LoRA;
- `compile`: TorchCompileModel, then `compile_dequant` (in their own server: in 0.1.3 the switch is process-wide).

The saved latents and conditionings are compared bit for bit, and so are the memory decisions: the batch shape of every model call, full loads with their size, partial loads, dynamic VRAM staging, unloads. 0.1.3 runs twice first. If a job's outputs differ between the two runs, the job is reported as non-deterministic and its values are not compared. Its status, the names, dtypes and shapes of its outputs, and its decisions are still compared. Decisions that differ between the two runs are not held against the candidate. A job that fails in 0.1.3 must fail the same way. It needs `anima-turbo-v1.1-Q4_K_M.gguf`, `miaomiaoHarem_anima15_txt.safetensors` and `anima-turbo-lora-v0.2.safetensors`, takes about 8 minutes on an RTX 3050 Laptop the first time (0.1.3 twice and the candidate) and about 3 minutes after that, and passes further flags to ComfyUI (`--flags=--disable-dynamic-vram`).

The comparators were themselves tested with 29 deliberate changes to a copy of the pack (`bench/mutants.py`, 2 to 3 hours for all of them; `PLAN.md`, M2). Every change that alters what a user gets must be flagged, and an unchanged copy must not be. All 26 such changes were flagged: 19 in the first round, and the other 7 once the gaps that round exposed were closed. Of the 3 controls (no change, a changed comment, the same operation written differently), only the unchanged copy was ever flagged. That happened twice, both times because of the environment, which is now pinned (ComfyUI's RAM-pressure cache, the `torch.compile` caches).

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

After the release, 2481 jobs were run on the same laptop (RTX 3050 4 GB, 15 GB RAM, NVMe and a 5400 rpm HDD): 22 diffusion models, 10 text-encoder families, GGUF-Next v0.1.0 (`29360ec`) against city96 and nine other packs, 25–28 November 2026, every pack under the same conditions. The goal was to find what GGUF-Next lacks and what to work on next, not to rank the packs. The summary and the problems it found are in the [README](../../README.md#benchmark).

- Report, harness, the workflow of every job, logs and timings: [Zrn59/ComfyUI-GGUF-Next-benchmark](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark).
- Full package with every image, latent and video: [Hugging Face](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark).
- `bash verify/run_all.sh` in that repository recomputes every table from the raw outputs, with no GPU and no models.

## Check for 0.1.1

On the same RTX 3050 Laptop: the 25 pytest cases pass on CUDA with `GGUF_TEST_COMPILE=1` and ComfyUI 0.42.1, with `gguf` 0.13.0 (torch 2.9.1), 0.17.1, 0.19.0 and master (torch 2.12.1), and on the CPU. The loader tests also pass with the current ComfyUI master. `comfy.storage.fast_storage()` reports the 5400 rpm HDD as slow and the NVMe btrfs partitions as unknown. The two fixes were first checked on real models in the benchmark (suites 17d/17e and 20f); the 0.1.1 code was not rerun on those models.
