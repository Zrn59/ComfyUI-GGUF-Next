# ComfyUI-GGUF-Next 0.2 — redesign plan, rev 2 (after independent review, all decisions folded in)

Approved 2026-12-03. Work happens on branch `next-0.2`, one commit per milestone. The decision log is in §9.

## Progress

| M | Status | Result |
|---|---|---|
| M1 Compatibility harness | **done** | see below |
| M2 Correctness comparators | **done** | see below |
| M3 Bench & profiling + spikes | next | |
| M4–M13 | pending | |

### M1 — compatibility harness (done 2026-12-03)

What was built:
- `tests/comfy_probe.py`: loads the pack through ComfyUI's own custom-node loader in a separate process and
  reports `/object_info` (mirror of `server.py`'s `node_info`) or replays other packs' calls.
- `tests/compat/interface_<era>.json`: the interface of every release — city96 `6ea2651` (city96's `main`
  is still there), GGUF-Next 0.1.0, 0.1.1, 0.1.2, 0.1.3 — generated from git by
  `tests/make_interface_snapshots.py`. History confirms each release only appended optional inputs.
- `tests/test_interface.py`: the six nodes are exactly the 0.1.3 interface and compatible with every era;
  widget values saved by every era restore onto the same inputs (positional and named).
- `tests/compat/frontend_restore_1.59.6.json` + `tests/test_interface_rules.py`: workflows saved in every
  era's format were loaded into the real ComfyUI frontend 1.59.6 (throwaway server, browser): the restore
  model in `tests/interface_compat.py` predicts every value, 0 mismatches in 30 nodes × 2 restore modes;
  every kind of breaking change is caught (mutation tests).
- `tests/test_facades.py`: MultiGPU, KJNodes, Trellis2-GGUF, image metadata extension and WanVideoWrapper
  call patterns against the pack mounted as `ComfyUI-GGUF`.
- `tests/test_comfy_contract.py`: 39 required + 14 optional ComfyUI APIs with the parameter positions we
  rely on; patcher overrides must accept every parameter ComfyUI passes.
- CI: kernels × gguf 0.13 / latest / llama.cpp master; integration on ComfyUI v0.3.68, v0.46.4 and master;
  Windows job (informational until it passes once). Docs: the GPT-OSS claim corrected (D8).

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI v0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 215 passed, 1 expected failure | 92 s |
| Full suite, ComfyUI v0.3.68 (lower end of the window, CPU) | all passed (one older test gated on `CastBiasWeightContext`) | 35 s |
| Interface probe / facade probe (each a separate interpreter) | pass | 10 s / 7 s |
| Real frontend 1.59.6 vs restore model | 0 mismatches / 60 node restores | — |
| Benchmarks | none in M1 | — |

Found by the harness: `GGUFModelPatcher.patch_weight_to_device` lacks `return_weight`/`force_cast`
(ComfyUI ≥ the version that added them passes `return_weight=True` when saving a model): reported as an
expected failure on those versions, fixed in M5. On v0.3.68 the override is still compatible.

What could still be better:
- The real-frontend check is a one-time golden; re-run it when the frontend's restore code changes (the
  procedure is in `tests/compat/README.md`), ideally automated with a headless browser in CI.
- The Windows CI job is unverified until it runs on GitHub.
- Facade checks bind signatures and exercise loaders on tiny files; a full MultiGPU/KJNodes run with a real
  model belongs in the M3 e2e suites.
- The duplicate-install warning false positive (comfyui-multigpu) is fixed in M5.

### M2 — correctness comparators (done 2026-12-06)

What was built:
- `bench/compare.py` + `bench/worker.py`: 0.1.3 (`git archive 310ad73` → `.cache/baseline/310ad73`) and the
  current code run the same scenarios, every scenario in a fresh interpreter of its own. A process carries
  `torch.compile` state and lookup tables from one scenario to the next, and 0.1.3's results are cached per
  scenario. Tensors are compared as integer views (NaN payloads and signed zeros count), recorded results for
  equality. 0.1.3 outputs are cached per environment
  (Python, torch, CUDA, GPU, gguf, ComfyUI, scenario code hash, pinned variables); `--determinism` runs 0.1.3
  twice (R4).
- `bench/corpus.py`: 29 synthetic GGUFs — diffusion layouts, prefixes, sd.cpp names, unknown archs, 5-D
  (`orig_shape`), tokenizer blobs, ConvRot Q8/Q4/Q1 (+ retired and future formats), every text-encoder family
  (llama, qwen2, qwen3, mistral3 tekken, gemma2/3/4 incl. the ComfyUI layout, qwen3.5, t5, qwen2.5-VL and
  qwen3-VL with and without mmproj), files without an arch.
- `bench/scenarios/`:
  - `kernels`: every type × sane/random/special blocks × dequant {none, f16, bf16, f32} × output {f16, bf16, f32}.
  - `state_dicts` and `real_files`: keys, shapes, qtypes, raw bytes of every tensor, dequantized values with
    dtype and shape (local files: the first 3 tensors of each type), tokenizers, metadata.
  - `layers`.
  - `lora`: 24 runs — LoRA, LoHa, LoKr, DoRA, OFT, BOFT, GLoRA, diff, set, offsets, strengths 0/−1/2.5,
    stacked, every `patch_dtype`, `patch_on_device`, partial loads (layers past the budget, or all of them,
    offloaded).
  - `compile`: TorchCompileModel-style, `compile_dequant`, fp32 reference.
  - `compile_kernels`: `compile_dequant` on every quantized type, sane and special blocks, three
    dequant/output combinations.
  - `interop`: hooks, ModelMerge (the value each key hands over, and a real ModelMergeSimple of two GGUF
    models), save, dtype leak.
  - `nodes`: the six nodes with every option value on the synthetic files. ComfyUI's model builders are
    replaced by recorders, which capture the state dicts, CLIP type and model options each node hands to
    ComfyUI; the patcher class and attributes, model size, VRAM reserve, `memory_required` and layers it gets
    back; and the process-wide dtype/compile switches.

  gguf-py vs kernels bitwise stays in `tests/test_dequant.py`.
- `bench/e2e.py` + `bench/helper_nodes/`: a throwaway ComfyUI server per side and configuration
  (`--base-directory`, only the pack and the helper pack in `custom_nodes`, `--cache-classic`).
  - API prompts carry every widget value: ComfyUI hands an omitted optional input to the node as `None`,
    which the frontend never sends.
  - Latents and conditionings are compared bitwise, and so are the decisions: the batch shape of every
    `apply_model` call, full loads with their size, partial loads, lowvram patches, dynamic staging, unloads.
  - 13 jobs on Anima Q4_K_M 512² in three configurations:
    - `default` (`--reserve-vram 0`): cfg 1, cfg 4, LoRA, CLIPLoader (GGUF) on safetensors, Advanced
      `dequant_dtype=target`, `model_dtype` fp16/bf16, `dynamic_vram` ± LoRA;
    - `partial` (`--reserve-vram 2.5`): cfg 1, LoRA;
    - `compile`: TorchCompileModel, `compile_dequant`.
  - 0.1.3 runs twice first and is cached per environment. When the two 0.1.3 runs of a job give different
    values, those values are not compared, but the job's status (or the way it fails), output names, dtypes
    and shapes, and decisions still are.
- Pinned environment for every comparison process (`PINNED_ENV` in `bench/common.py`, R3): a private, empty
  inductor cache, `TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO=0`, `TORCHINDUCTOR_DETERMINISTIC=1` (why: below).
- `bench/mutants.py`: the mutation test of the comparators (below), re-runnable. The edits are written against
  0.1.3's source and the copies start from 0.1.3, so it keeps working while the runtime code changes.
- `tests/test_compare.py`: the quick set inside pytest (CPU; + CUDA with `GGUF_TEST_DEVICE=cuda`) and the
  e2e verdict rules; CI checkouts fetch the full history.

Numbers (this laptop; candidate = this branch, whose runtime code is still 0.1.3, so this checks the harness):
| Comparison | CPU | CUDA |
|---|---|---|
| kernels | 975 tensors identical (25 types × 3 corpora × 13 dtype combinations; Q8_1 has no kernel on either side) | same |
| state_dicts | 29 synthetic files: 260 tensors (149 dequantized) identical, 4 expected load errors identical | same |
| real_files | all 11 local files (4 diffusion models, 7 text encoders; 70.9 GB, 10,246 tensors) identical; 34 min for both sides, peak RSS 10.8 GB. Run before the deterministic-mode pin and the per-scenario processes; neither applies to it (it compiles nothing and ran alone) | — |
| layers / lora / compile / compile_kernels / interop | 86 / 50 / 12 / 147 / 8 tensors identical | 124 / 50 / 12 / 147 / 8 |
| nodes | every record identical | same |
| 0.1.3 run twice (R4) | deterministic in every scenario | same |
| Quick set with `--determinism`, both devices | 16 min (0.1.3 twice and the candidate, one process per scenario) | |
| e2e, 13 jobs in 3 configurations | — | 13/13 identical incl. decisions, 0.1.3 deterministic (TorchCompileModel: the same latent from 7 fresh servers in 3 runs); 8.6 min with 0.1.3 twice, 4 min with the `compile` baseline cached |
| pytest, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 217 passed, 1 expected failure, 380 s (including the comparison on CPU and CUDA) | |
| Benchmarks | none in M2 | |

Mutation test (`bench/mutants.py`): 29 copies of 0.1.3 with one deliberate change each.
- 3 controls: no change, a comment, `torch.mul(d, x)` for `d * x`.
- 26 changes:
  - kernels: fused multiply-add in Q4_K, fp32 Q8_0 scale product, canonical NaN, signed zero, flat dequant
    shape;
  - layers: `target` ignored, bias added after the GEMM, fp32 embedding gather;
  - LoRA: math in the weight dtype, node-level `patch_dtype` default, offsets dropped, LoRA lost under partial
    load;
  - compile: `dynamic=True`, plain-tensor fix removed;
  - memory accounting: `temp.weight` removed, temp estimate in fp32, reserve ×5, reserve summed;
  - options: `model_dtype` swapped, dynamic-VRAM compute in fp32, DualCLIP type ignored, `compile_dequant`
    inverted;
  - loader: Gemma norm pattern, llama permute, embedding dtype, error text.

Results by round:
- Round 1: 19 of 26 caught by real output differences. The 7 misses were the predicted blind spots: LoRA
  lost under partial load, `dynamic=True`, plain-tensor fix, temp estimate in fp32, `model_dtype` mapping,
  dynamic-VRAM compute precision, DualCLIP type. The unchanged copy was flagged: ComfyUI's RAM-pressure cache
  re-ran the text encoder in one server and not in the other.
- Fixes. Detectors added: the `nodes` recorder, `compile_kernels`, partial-load LoRA runs, merge values
  instead of keys, dequantized shapes, the e2e `partial` and `compile` configurations and the
  Advanced-option jobs. The e2e setup changed:
  - prompts send every widget value;
  - "MB loaded" is a decision;
  - `--cache-classic`;
  - decisions that vary between the 0.1.3 runs are not held against the candidate;
  - reserve flags are 0 / 2.5 (1.0 was not reliably partial);
  - "0 models unloaded" is ignored.

  Two defects in the harness itself: a job failing in 0.1.3 was classified non-deterministic and never
  compared, and jobs whose names share a prefix read each other's outputs.
- Round 2, 11 mutants: the 7 misses, plus 4 that round 1 caught only with a detector not aimed at them. All
  11 were caught by the intended detector. The unchanged copy was flagged again: `compile_kernels` differed
  between processes because of the shared inductor cache and torch's local shape profile, so both are now
  pinned.
- Final checks:
  - The unchanged copy is identical in every scenario on both devices.
  - `dynamic=True` is caught.
  - The final e2e run showed TorchCompileModel non-deterministic with empty caches: two outcomes, latents up
    to 1.37 apart. Fixed with `TORCHINDUCTOR_DETERMINISTIC=1`.
  - A job classified non-deterministic still had its status, outputs and decisions skipped. That is fixed
    and unit-tested.
  - Scenarios shared one worker process, while 0.1.3's results are cached per scenario. pytest's candidate
    ran `kernels` before `compile_kernels`, but the cached 0.1.3 result came from a process without
    `kernels`. 7 IQ cases on CUDA then differed by one bf16 rounding step (the mechanism is under "0.1.3
    behaviour" below). Every scenario now runs in a process of its own.
  - On the final harness, through `bench/mutants.py`: the two controls from round 1 (a comment,
    `torch.mul`) are identical on CPU and CUDA. The plain-tensor mutant is flagged: TorchCompileModel fails
    with the `rms_rope_split_half` TypeError that 0.1.3 fixed.
- Not re-run against the final harness: the 19 round-1 catches (about 2 hours for all 29). Since then the
  harness only gained detectors and changed the e2e reserve flags.

0.1.3 behaviour recorded (settles what the plan left open):
- **E3 exists**: hook (scheduled) LoRAs do not reach quantized weights (`hook_lora_reaches_quantized_conv`
  false), but do reach F16 GGUF weights (`hook_lora_reaches_f16_lin3` true). M6 fixes it; the Legacy node
  reverts it.
- **E1 confirmed**: `dequant_dtype="target"` set through one loader changes another GGUF model's output. The
  node recorder shows the mechanism at the loader level: the last loader's `dequant_dtype`, `patch_dtype` and
  `compile_dequant` stay set for the whole process.
- Saving a GGUF model fails with `RuntimeError: only Tensors of floating point dtype can require gradients`
  (ComfyUI wraps the raw uint8 weight in a `LazyCastingParam`). That is more than the `return_weight`
  TypeError the contract test predicts: M5 must hand ComfyUI dequantized weights.
- ModelMerge with a GGUF model as the patch source fails. `get_key_patches` reads every state-dict key, and
  the fake `temp.weight` key (the VRAM estimate of the largest layer) is no attribute → `AttributeError:
  'Linear' object has no attribute 'temp'`. Every loaded GGUF model has that key, so ModelMerge* with a GGUF
  second model always fails (city96 too).
  Without the key, the merge receives raw quantized blocks and a real ModelMergeSimple of two GGUF models
  fails: `The size of tensor a (256) must match the size of tensor b (144)`. M5 must hand the merge
  dequantized weights.
- Partial loads give the same outputs as full loads, with LoRAs too: `GGUFModelPatcher.load` forces
  `force_patch_weights=True`, so offloaded layers get their patches at load and no lowvram patches exist.
  Without it, ComfyUI attaches `LowVramPatch` hooks that GGML layers never call, and the LoRA is lost (the
  `n-lowvram-lora-dropped` mutant). Any new backend must keep this.
- Memory decisions change outputs (R2 evidence): a VRAM reserve 5× larger (863 instead of 173 MB on Anima)
  made cfg 4 run cond and uncond as 8 single calls instead of 4 batches of 2, and the latent changed by up to
  4.13.
- torch.compile accuracy: on CUDA (fp16 compute) both compiled paths (TorchCompileModel, `compile_dequant`)
  are further from fp32 than eager on the Q4_K Linear: max |Δ| 0.0060 vs 0.0033; on CPU (bf16) closer
  (0.032 / 0.030 vs 0.040). These are the bars for E4/E5.
- torch.compile reproducibility: 0.1.3's own compiled output depends on the compile caches. With a shared
  inductor cache, `compile_dequant` output changed between processes (local shape profile). With empty
  caches, TorchCompileModel on Anima gave one of two latents in fresh processes, up to 1.37 apart, depending
  on inductor timing its kernels. A user with a warm cache gets a stable result; a cleared cache or a new
  torch can change it. This sets the context for E4/E5: compiled output is not stable across environments
  even in 0.1.3.
- `compile_dequant` output also depends on the process's history.
  - The mechanism: the eager warm-up call builds a type's lookup tables only for the dtype of that call. If
    the bf16 copy of an IQ grid does not exist yet when the type is compiled for bf16, it is built during
    tracing. The lock around the table cache causes two graph breaks, and the split graph rounds
    differently.
  - Measured on CUDA, IQ2_S sane blocks bf16→bf16: 702/4352 elements differ by one bf16 step (max 0.0078);
    IQ1_S, IQ2_XS and IQ3_S likewise.
  - In ComfyUI this happens when a type's first call in the session used another `dequant_dtype`, e.g.
    after switching the Advanced loader from default to bfloat16.
  - The Legacy node (E5) must reproduce compiled output from a defined state, and the new kernels must not
    take locks inside traced code.
- torch 2.12.1 still miscompiles `compile_dequant` with `dynamic=True`: Q2_K, Q3_K, Q6_K, TQ1_0 and TQ2_0
  with bf16 dequant, on CPU and CUDA (errors up to 2.7e8, NaNs in other places). 0.1.3's comment says this
  of torch 2.11, so `dynamic=None` stays (M9).
- Anima on 4 GB: cfg 4 batches cond+uncond (`[2, 16, 1, 64, 64]`); the stock CLIPLoader encoder loads on
  the dynamic path, the GGUF UNet and CLIPLoader (GGUF) on the classic one (`loaded completely`).
- ComfyUI's BOFT adapter compares `alpha > 0` with `None` when a LoRA has no alpha key: it logs an error and
  skips the patch (a ComfyUI bug; the corpus gives BOFT an alpha).

What could still be better:
- e2e covers one family (Anima) at 512² in the default dynamic-VRAM mode. Qwen-Image / LTX / MiniMax and
  their encoders, `--disable-dynamic-vram`, and cgroup-constrained runs come with M3 (e2e-full, S3).
- CI compares on CPU only; CUDA comparisons and e2e run locally.
- LoRA on a GGUF CLIP model is not exercised on its own. It runs the same patcher and layer code as the
  diffusion path (ComfyUI maps the keys), and the local Anima LoRA has no text-encoder keys. An e2e job with
  a text-encoder LoRA joins in M3.
- Decisions are parsed from ComfyUI log lines; a format change shows up as "decisions differ", not silently.
- The kernel goldens are regenerated from 0.1.3 per environment rather than stored. A torch upgrade that
  changes cast rounding moves both sides together (intended: bit-identity is claimed per environment).
- The comparators run inductor in deterministic mode, so they check the code, not the kernel choice a user's
  machine makes. Deterministic mode may pick slower kernels, so compile timings come from M3's benchmarks,
  not from the comparators.
- Re-run the whole mutation test (`bench/mutants.py`, 2–3 h) once against the final harness, and add mutants
  for the new code as M4+ replace modules: these mutants only edit 0.1.3's source.
- The ConvRot VRAM reserve adds a fixed 192 MiB (3 chunks) whatever the layer size. It could be tighter, but
  any change moves `memory_required` (R2), so it waits for the decision gate.

## Context

GGUF-Next v0.1.3 (`310ad73`) is correct (bit-identical to city96 on regular quants, kernels bit-exact with
gguf-py) but grew by accretion. The goal stays: a new backend behind the frozen six-node interface, proven
equal by an automated harness and proven better by benchmarks against v0.1.3 on this machine
(RTX 3050 Laptop 4 GB, 15 GB RAM, NVMe/btrfs; `~/ai_venv`: torch 2.12.1+cu132, triton 3.7.1, gguf 0.19.0,
comfy-kitchen 0.2.41, comfy-aimdo 0.6.0; ComfyUI 0.46.4 at `~/AI/ComfyUI`).

How rev 1 was reviewed: ten areas (interface, classic ComfyUI internals, dynamic VRAM, kernels, format,
memory, LoRA, text encoders, tests, performance) were examined by reviewer agents; their runs were cut by
usage limits, so the 30 transcripts were salvaged and read in full. Every load-bearing finding was then
re-verified with targeted greps, kernel numerics by GPU experiment, and the Nov-2026 benchmark's raw data was
re-analysed. city96 upstream was checked on GitHub (HEAD still `6ea2651`, 2026-01-12). Not done (usage
limits): the multi-agent architecture panel; the comparison in §4.1 is mine.

---

## 1. What changed vs rev 1, and why

| # | Rev 1 | Rev 2 | Why (evidence) |
|---|---|---|---|
| 1 | Own classic memory engine: prefetch stream, pinned ring, pread/O_DIRECT >RAM streaming | Classic: join ComfyUI's **existing** async-offload protocol + restore-on-unload + readahead hints. Dynamic: GGUF **file slices** so aimdo streams from disk | ComfyUI already overlaps copies with compute (`--async-offload`, on by default on NVIDIA, `comfy/ops.py:385-503`); quantized GGUF layers bypass it with a blocking pageable `.to()`. aimdo already streams file→VRAM, but only for tensors carrying `_comfy_tensor_file_slice` (`comfy/memory_management.py:20`), which GGUF tensors lack. Models sit on btrfs zstd (O_DIRECT falls back to buffered on compressed extents). The "LRU thrash" premise was wrong (§2 row 8) |
| 2 | Classic path is the main path, dynamic a thin adapter | **Native-first**: the dynamic (aimdo) backend is the strategic path; classic gets surgical fixes | ComfyUI 0.46.4 announces `--disable-dynamic-vram` "will be removed soon" and recommends dynamic VRAM for GGUF (`main.py:683`). In a dynamic ComfyUI a classic GGUF patcher forces other models out (`free_for_dynamic=False`), misses block prefetch (`comfy/model_prefetch.py`, dynamic-only) and is not treated like dynamic outputs by the RAM-pressure cache (`comfy_execution/caching.py:518`) |
| 3 | Replace the `GGMLTensor` subclass by an immutable GGUFWeight + carrier | Keep a **GGMLTensor-compatible carrier** on the classic path (hacks contained, behaviour frozen); QuantizedTensor layout on the dynamic path | The subclass is de facto API (Trellis2, MultiGPU use `tensor_type`/`tensor_shape`, raw-byte `numel()*element_size()`); its class name keeps GGUF out of ComfyUI's pin gate (`PINNING_ALLOWED_TYPES` = Tensor/Parameter/QuantizedTensor, `model_management.py:1646`), which on 15 GB is a feature |
| 4 | Bit-identity = kernels | Bit-identity also covers **memory-dependent decisions and environment**; five **documented exceptions** (E1–E5) change default outputs, and a new **GGUF Legacy Processing** node reproduces v0.1.3 bit for bit (§4.2) | Cond batching compares `memory_required*1.5` with free VRAM (`samplers.py:282,447`), so a different footprint can change the batch and the bits; `dequant_dtype`/`patch_dtype` are class attributes on the shared `GGMLOps.Linear` (last loader wins, CLIP included); other installed packs switch TF32 on globally. User decisions (§9 D2, D3, D5) |
| 5 | Build single-launch kernels for speed | Kernels are **gated by a profiling spike (S1)**; compat route chosen by spike S4 (hand-written Triton vs inductor `emulate_precision_casts`) | Compat Triton kernels reproduce eager bits (verified, §2 row 6), but kernel speed did not reach the step: in the benchmark `compile_dequant` (kernels 3.5× faster) gave −0.7% at 1024²; `dequant_dtype=bfloat16` gave −2.6% |
| 6 | LoRA computed once and cached | **Exact fused LoRA application** + adapter factors kept resident/pinned; full cache only as an opt-in where it fits | Typical LoRAs patch ~100% of the weights: Anima turbo LoRA 2.04 G of 2.09 G elements → 3.8 GiB bf16; Qwen-Image viggle r256 → 13.2 GiB. The measured ~0.3 s/step (+17% at 1024²) is mostly fp32 elementwise traffic, fusable exactly |
| 7 | Exact VRAM reserve via the patcher | Keep v0.1.3's mechanism and formula unchanged | `estimate_memory` calls `model.model.memory_required` (`sampler_helpers.py:177`); no per-model reserve API exists; changing it can flip cond batching |
| 8 | "Per-model options" (unspecified) | Options live on the patcher, are **part of its patch identity**, are applied whenever ComfyUI (re)loads or re-patches a clone, plus an APPLY_MODEL wrapper per forward for diffusion models. `dequant_dtype`, `patch_dtype`, `compile_dequant` become **per model** in the old nodes | Clones share one `nn.Module`; clones with equal `patches_uuid` skip the reload, so load-time-only options go stale. User decision D2 |
| 9 | Keep token embeddings quantized (same values, 3× less RAM) | Only with **exact fp16-table emulation per tensor**; the win is RAM at rest, not peak | With `out_dtype=None` the gather path returns fp32, the fp16 table fp16; Gemma's scaled embedding rounds differently; tied-logit callers take the whole table |
| 10 | Own lazy reader (zero-copy) | Own lazy reader for **text-encoder load time** and **5-D tensors**; vendored type tables | Tensor data is already zero-copy. But `GGUFReader` costs 6.5–24 s and 0.5–1.35 GB RSS per open on llama.cpp text encoders (opened twice by v0.1.3); a struct parser takes 0.005–0.07 s. gguf-py master rejects tensors with >4 dims (existing Wan/Hunyuan GGUFs) |
| 11 | GPT-OSS key-map adapter | A new **GGUF `MoEExperts` op** (in M10) | GPT-OSS and Ming-Image text encoders call `ops.MoEExperts`, defined only in MixedPrecisionOps (`comfy/ops.py:1698`); with GGMLOps they cannot be built at all (the docs claim otherwise; corrected in M1) |
| 12 | "Wherever city96 works" | Support window **ComfyUI v0.3.68 → latest**, both ends + weekly master in CI | v0.1.3's global `cast_bias_weight` wrapper passes `offloadable` positionally; v0.3.67's function takes 5 parameters (`git show v0.3.67:comfy/ops.py`) → every model breaks below v0.3.68 |
| 13 | — | **De facto Python API frozen** behind root facades, with tests | MultiGPU, KJNodes, Trellis2 call `UnetLoaderGGUF().load_unet(...)` positionally, `GGUFModelPatcher.load(force_patch_weights=True)`, `ops.GGMLOps`, `loader.gguf_sd_loader`, `dequant.dequantize_tensor` — when the pack sits in a folder named `ComfyUI-GGUF` (drop-in install) |
| 14 | Big-bang core first (M2–M4 deliver nothing) | Harness → spikes → user wins in payoff order; every milestone a pre-release | Each milestone must be runnable and measurable on its own |
| 15 | Benchmarks unspecified | Protocol with measured noise floor (≈1% at 1024², ≈2% at 512²), ABBA rounds, quiet + constrained machine states, decisions logged | Benchmark data: 0.3–0.9% spread at 1024², 1.4–2.0% at 512² with thermal drift; the machine now has ~2 GB free RAM vs 10–12 GB during the Nov benchmark |
| 16 | Tests: snapshot + comparators | Plus fp16/bf16 **bitwise goldens** (int views: NaN payload, signed zero), TorchCompileModel checks, all LoRA adapter types, interop (hooks, merge, save, MultiGPU), determinism double-baseline, ComfyUI API contract tests, Windows CPU CI | Current tests check low-precision output only for closeness and treat NaN==NaN, 0.0==−0.0 |
| 17 | — | **New kernels are used under `torch.compile`**; TorchCompileModel output may change in the last bits (exception E4) | User decision D3; v0.1.3's eager dequant ops were traced and fused by inductor |
| 18 | — | **GGUF Legacy Processing (v0.1.3)** pass-through node (optional MODEL and CLIP) + one-time divergence warning | User decisions D2, D5 |

---

## 2. Assumption check (rev 1 vs reality)

| # | Rev 1 assumption | Verdict | Evidence |
|---|---|---|---|
| 1 | Frontend restores positionally (+ named on new saves); only appended optional inputs are safe | **Partly** | Positional is the default even for new saves; named restore only with the experimental `Comfy.Workflow.NamedValuesRestore` (default false) or a node's `fallbackWidgetsValuesNames` (frontend schema field, backend never sends it). Append-only rule holds. API prompts are matched by name (`execution.py`, `f(**inputs)`) |
| 2 | No env vars are read | **Correct** | Repo (excl. tests) and city96 read none |
| 3 | Frozen interface = 6 nodes | **Correct, extended** | city96 HEAD = `6ea2651`: no upstream input changes since the fork; the local "city96" copy is leejet's fork `373048b`. Also frozen: folder keys `unet_gguf`/`clip_gguf`, Python facades (§1 row 13) |
| 4 | Works wherever city96 works | **Wrong** | v0.1.3 needs ComfyUI ≥ v0.3.68 (code reading; not yet run on an old tag) |
| 5 | Subclass is pure liability | **Partly** | §1 row 3 |
| 6 | Single-launch Triton kernels reproduce eager bits | **Correct (3 types so far)** | GPU experiment: Q4_K, Q6_K, IQ4_XS, compute {native, fp16, bf16, fp32} × output {fp16, bf16, fp32} × data {sane, subnormal, huge, NaN/Inf}, FMA fusion on and off: 0 mismatches incl. NaN payloads. Other 23 types untested |
| 7 | Step is launch-bound at 512²; such kernels recover 0.617 → 0.416 s | **Unverified, partly contradicted** | `compile_dequant` gave −0.7% at 1024² despite 3.5× faster kernels; arithmetic predicts ~17% dequant share. Nif00's speed source unknown → spike S1 |
| 8 | Models > RAM thrash the page cache (near-0% hits) | **Wrong on this box** | Benchmark monitor data, LTX-2.5 15.7 GB, round 0: steady 14 s steps, GPU 82%, file RSS ~11 GB, 7–30 k faults/step → ~80–90% hits (MGLRU). Round 1 collapsed (56–73 s steps, ~1 M faults/step, GPU 21%) under memory pressure |
| 9 | No transfer/compute overlap on the classic path | **Partly** | True for quantized GGUF layers (blocking pageable copy → `cudaStreamSynchronize`); unquantized GGUF layers already use ComfyUI's two-stream offload |
| 10 | GGUF weights get pinned | **Wrong** | `Parameter(GGMLTensor)` keeps the class name and fails the pin gate; a Parameter/QuantizedTensor carrier would be pinned up to ComfyUI's cap (~11.2 GiB here) |
| 11 | `patch_on_device` keeps LoRA patches on the GPU | **Wrong** | `move_patch_to_device` does not recurse into `LoRAAdapter` objects; factors are copied host→device per call; no measurable effect in the benchmark |
| 12 | LoRA can be computed once and cached | **Wrong for this hardware** | §1 row 6 |
| 13 | Quantized embeddings give the same values | **Partly** | §1 row 9 |
| 14 | VRAM reserve can move to the patcher | **Wrong** | §1 row 7 |
| 15 | Own lazy reader is better | **Correct, other reasons** | §1 row 10 |
| 16 | GPT-OSS is a key-mapping job | **Wrong** | §1 row 11 |
| 17 | Fused GEMV is a big win for batch-1 text encoders | **Overstated** | ComfyUI pads prompts (e.g. 1024 tokens for LTX Gemma 4): that is GEMM. Fused dequant-GEMM mainly saves VRAM |
| 18 | Q8_0 → int8 tensor-core GEMM via comfy_kitchen | **Unverified** | kitchen int8 layouts are per-row/tensorwise, Q8_0 has per-32 scales → lossy transcoding only; sm_86 support unchecked |
| 19 | dynamic_vram=on is bit-identical to the classic path | **Partly** | Verified on cfg-1 workloads only; cond batching and memory-dependent choices untested under pressure → spike S3 |
| 20 | One QuantizedTensor representation could serve both paths | **Partly** | Casting works, but the classic ModelPatcher would bake LoRA into dense weights, pin mmap data, and MixedPrecisionOps hard-codes its formats |
| 21 | ModelPatcher interop is fine | **New bugs found** | v0.1.3 `patch_weight_to_device(key, device_to, inplace_update)` lacks `return_weight/force_cast` (`model_patcher.py:922`, called with `return_weight=True` at :310/:321) → saving a GGUF model raises TypeError; ModelMerge with a GGUF second model hits the fake `temp.weight` key; hook (scheduled) LoRAs probably skip quantized weights silently (code reading, unverified) |
| 22 | Embedding/Linear allocation | **New** | GGML `Embedding` still allocates the full vocab×hidden table before replacing it (Linear skips this) |

---

## 3. Gaps the review found (not addressed by rev 1)

**Frozen interface and de facto API**
- Root modules `nodes/ops/loader/dequant`, their symbols, signatures and attributes are used by other packs, which find the pack only under the folder name `ComfyUI-GGUF`.
- `INPUT_TYPES` must stay cheap and side-effect free (the metadata extension calls it for every node).
- Duplicate-install warning fires falsely on comfyui-multigpu (its `nodes.py` defines `class UnetLoaderGGUF`).
- CLIPLoaderGGUF with `.safetensors` drops embedded tokenizers (no metadata passed) — current behaviour, must stay; tests must cover safetensors and mixed gguf+safetensors pairs.
- `TripleCLIPLoaderGGUF` always uses `type="sd3"` (undeclared input), unlike the stock loader.

**Bit-identity traps** (rules R1–R5, §4.2): cond batching vs memory footprint; class-level legacy dtype
options; TF32 toggled by other packs (removebackgroundsuite, easy-use, layerstyle); cuBLAS bitwise
reproducibility only on a single stream (keep the LoRA matmul on the compute stream); "native precision,
then cast" ordering.

**Memory on 4 GB / 15 GB / > RAM**
- Unload copies GPU weights into new anonymous RAM and loses the mmap backing (classic) → RAM grows with model switching.
- mmap release round-trips every module through the GPU (`nodes.py:117,154`): VRAM spike up to the largest module (e.g. a 690 MB embedding) and double PCIe traffic; a CPU-side copy gives the same bytes.
- `args.cuda_malloc` is on by default here → ComfyUI's cast-buffer path is skipped; per-layer allocations on the offload stream.
- LoRA tail peaks ~12 B/element on the patched layer > the 5.5 B/element Q4_K reserve.
- The benchmark ran with 10–12 GB free RAM; today ~2 GB → memory claims need a defined machine state (§6).

**ComfyUI / gguf / platform compatibility**
- ComfyUI moved 46 minor versions in 11 months; internals we touch change (`cast_bias_weight` gained `offloadable`, `compute_dtype`, `want_requant`; validate_prompt became async) → contract tests and feature detection.
- comfy_kitchen since v0.8.0, aimdo since v0.12.0, dynamic VRAM default since v0.16.0, file slices since v0.18.0; aimdo: Linux + Windows, NVIDIA + ROCm ≥ 7.14 (else flag), no macOS.
- gguf-py master: >4-dim tensors rejected, length caps, bounds checks; big-endian files wrong after `torch.from_numpy`; GGUF v1 unsupported; split files unsupported in v0.1.3.
- Windows (likely most users) cannot be tested here: mmap/standby-list behaviour, commit charge, no `fadvise`, triton-windows, file locks on mmapped files.

**Test gaps**: no fp16/bf16 bitwise goldens; LoRA covered only for the dynamic patch class; no
hooks/merge/save/MultiGPU interop tests; no offload/pinning/unload/mmap-release tests (CPU-only suite); Triton
never runs in CI; no determinism double-baseline; harness lacks ABBA ordering, `/proc/<pid>/io`, torch peak
VRAM, and logging of batching/partial-load/attention/VAE-tiling decisions.

---

## 4. Architecture, rev 2

### 4.1 Alternatives, compared honestly (B chosen, §9 D1)

| | A. Rev 1: own core + own classic engine | **B. Native-first (chosen)** | C. Dynamic-only | D. Compute-first |
|---|---|---|---|---|
| Idea | Own prefetch/pinned ring/>RAM streaming; thin dynamic adapter | GGUF becomes a first-class ComfyUI quant format on the dynamic path; classic path keeps its semantics with surgical fixes through ComfyUI's own protocols | Only invest in dynamic; classic = v0.1.3 code | Fused quantized GEMM/int8 cores as the core compute |
| Bit-identity risk | High (new engine changes memory state → batching) | Low on classic (same memory semantics); medium on dynamic (gated by S3) | Low | Only opt-in tiers can use it |
| > RAM | Own code on a wrong premise, fragile on btrfs/Windows | aimdo file streaming (dynamic) + readahead/async (classic) | aimdo only | Not addressed |
| 4 GB VRAM | Pinned ring competes with ComfyUI's budget | ComfyUI's budgets and cast buffers | Same as B on dynamic | Saves dequant temporaries (opt-in) |
| Upstream direction | Against (classic being retired) | With (upstream recommends dynamic for GGUF) | With | Neutral |
| Churn exposure | Many internals | Dynamic internals (vbar, file slices, kitchen) → contract tests | Same as B | Torch/Triton versions |
| Code size | Largest | Medium | Smallest | Large kernel work |
| Old ComfyUI / CPU / MPS / DirectML | Own paths | Classic backend | v0.1.3 | Not addressed |

Delivery is strangler-style (new modules swapped in one at a time); D's ideas live on as opt-in tiers.

### 4.2 Bit-identity rules and documented exceptions
- **R1 Same math**: on the six old nodes' default paths every tensor goes through the same ops, in the same order and dtypes, as v0.1.3 (native kernel precision, then cast). Faster kernels only when bitwise equal (compat tier). Exceptions E1–E5 below.
- **R2 Same memory semantics**: `memory_required` formula and placement, `module_size`/raw-byte accounting unchanged; any change that alters free VRAM must show identical cond-batching decisions (logged per step).
- **R3 Environment pinned and recorded** in tests: TF32/matmul precision, cudnn flags, deterministic mode, `cuda_malloc`, ComfyUI flags.
- **R4 Determinism first**: the baseline runs twice in fresh processes before any "identical" claim; non-deterministic jobs are classified, not compared bitwise.
- **R5 Every exception is reproducible**: models passing through **GGUF Legacy Processing (v0.1.3)** run with v0.1.3's processing and must be bitwise equal to v0.1.3.

| Exception (default path differs from v0.1.3) | Workflows affected | Reproduced by the Legacy node via |
|---|---|---|
| E1 `dequant_dtype`/`patch_dtype` are per model (no last-loader-wins leak into other GGUF models and CLIP encoders) | An Advanced loader with non-default dtypes together with other GGUF models/encoders; several loaders with different settings | Loaders keep recording the v0.1.3 global state on every execution; legacy layers read it at forward time |
| E2 `compile_dequant` is per model (no process-wide switch) | Several loaders where one enables compile | Same global record |
| E3 Hook (scheduled) LoRAs reach quantized weights | Hook-LoRA workflows on GGUF models (only if M2 confirms v0.1.3 skips them; otherwise no exception) | Legacy hook path |
| E4 New kernels under `torch.compile` (TorchCompileModel) | TorchCompileModel on GGUF models (last bits) | Reference ops while tracing |
| E5 `compile_dequant=True` uses precise kernels | Advanced loader with compile on (last bits) | v0.1.3's inductor path over the reference kernels |

Divergence warning: once per model per prompt, when E1–E3 change what a model computes compared with
v0.1.3, the log names the setting and the Legacy node; E4/E5 are stated once when a GGUF model is compiled.

### 4.3 Backends and weight representation
- **Classic backend** (dynamic VRAM off/unavailable, CPU, MPS, XPU, DirectML, ComfyUI ≥ v0.3.68): GGMLTensor-compatible carrier (same class name, attributes, raw-byte `numel`, logical `.shape`, clone/detach semantics). The `__torch_function__` toggle stays confined to load. The module-level `cast_bias_weight` wrapper stays (core models call it for q/k norms) but forwards all args/kwargs (incl. `compute_dtype`, `want_requant`), is idempotent, and is contract-tested.
- **Dynamic backend** (ComfyUI with aimdo): comfy_kitchen QuantizedTensor with the GGUF layout (v0.1.3 `dynamic.py` on the new core), file-slice annotation of unmodified tensors (disk-backed streaming), row-gather embeddings, LoRA per call in fp32, `dequant_dtype` carried in the layout params.
- **Which backend runs**: as v0.1.3 (`dynamic_vram="on"` → dynamic when available). Making dynamic the internal default needs the S3/M7 decision gate (bitwise incl. batching under quiet and constrained memory, and faster or leaner).

### 4.4 Module layout
```
__init__.py                 registration only (NODE_CLASS_MAPPINGS, display names)
nodes.py ops.py loader.py   frozen facades: v0.1.3 node classes (stay defined in nodes.py), public symbols,
dequant.py memory.py        signatures and attributes; thin re-exports into gguf_next/
dynamic.py
nodes_extra.py              GGUF Legacy Processing (v0.1.3), GGUF Backend Options, GGUF Inspect
gguf_next/format/           reader.py (lazy, bounded, 5-D, split files, offsets), qtypes.py (vendored table + IQ grids), tokenizers.py
gguf_next/kernels/          reference.py (v0.1.3 kernels verbatim), compat, precise, lora_fused, legacy_compile.py, dispatch.py (self-check gate, tracing rule)
gguf_next/arch/             registry.py (fingerprints shared with tools), diffusion.py, text_*.py, mmproj.py, moe.py
gguf_next/classic/          tensor.py, layers.py (GGMLOps), patcher.py, offload.py (async protocol, restore-on-unload, readahead, mmap release)
gguf_next/dynamic/          layout.py, patcher.py, fileslice.py
gguf_next/options.py        per-model options, patch identity, wrappers
gguf_next/compat/           comfy_api.py (feature detection), legacy_state.py (v0.1.3 global semantics, divergence warning)
bench/  tests/  tools/
```

Existing code reused (moved, not rewritten): kernel bodies and ConvRot decoding (`dequant.py`); key maps,
transforms and tokenizer builders (`loader.py`); `release_mmap_policy`, `DEQUANT_PEAK_BYTES`,
`reserve_dequant_memory` (`memory.py`); `GGUFNextLayout`, `native_dtype`, `regular_path_unet_dtype`
(`dynamic.py`); `GGUFLoraPatch`, patcher clone/load logic (`nodes.py`); `GGMLTensor`, embedding row/host
gather, `ggml_aware_cast_bias_weight` (`ops.py`); fingerprints (`tools/convert.py`); the benchmark harness
(`~/comfyui-gguf-test/benchmark-report/harness`).

### 4.5 Kernels
- Tier R (reference): v0.1.3 kernels verbatim — CPU/MPS/XPU/DirectML, the oracle, and the Legacy node's traced path.
- Tier C (compat): bitwise equal to tier R per (qtype, output dtype); hand-written Triton or inductor with `emulate_precision_casts` (S4 decides); registered as torch custom ops (`triton_op`/`wrap_triton` in torch 2.12, `custom_op` fallback) and used in eager and under `torch.compile` (E4); runtime self-check on first use per (device, qtype, dtype), mismatch → tier R + one warning (the ROCm gate).
- Tier P (precise): fp32 math, one rounding; for `compile_dequant=True` (E5); no further from fp32 than v0.1.3's compiled path on the Anima tensor corpus. The Legacy node keeps v0.1.3's inductor path.
- Tier F (opt-in fast math): fused dequant-GEMM (VRAM saving), lossy transcodes — Backend Options only.
- Priority set by S1: if dequant is not on the critical path, kernel work shrinks to the IQ/TQ types, CPU and LoRA fusion.

### 4.6 Memory
- Classic: mmap/copy policy unchanged; restore-on-unload (unmodified mmap-backed tensors are re-pointed to the file mapping instead of copied into anonymous RAM; the copy-to-RAM policy keeps its semantics); mmap release via CPU-side copy + `fadvise(DONTNEED)`; quantized layers join the offloadable cast protocol (copy raw blocks on the offload stream, dequantize on the compute stream after sync); `madvise(WILLNEED)` readahead for upcoming offloaded weights (Linux) if S2 shows value; GGUF weights are never pinned wholesale (explicit policy).
- Dynamic: aimdo file streaming via file slices; pins follow aimdo's budget; no own engine.
- VRAM reserve: v0.1.3 formula and mechanism (R2). HDD: copy policy as v0.1.3.

### 4.7 LoRA
- Default (exact): same op sequence as v0.1.3 — dequant → cast to compute dtype → `lora_diff` fp32 matmul on the compute stream (cuBLAS, unchanged) → one fused kernel for scale (the exact fp32 scalar PyTorch uses) → round → add → round. Adapter factors in pinned RAM (async copies, VRAM-neutral) or resident in VRAM when R2 allows. TF32 state respected.
- Hook LoRAs on quantized weights: E3. ModelSave and ModelMerge crashes fixed (no previous output existed).
- Opt-in (Backend Options): low-rank side path with offset support (ComfyUI's `LoraLoaderBypass` is a debug node and drops offset keys); patched-weight cache where it fits.

### 4.8 Text encoders and embeddings
- Reader: one lazy open per file, byte-identical tokenizer blobs; expected −6…−50 s per text-encoder load (to be proven).
- Embeddings: v0.1.3 fp16-at-load semantics by default; opt-in quantized table with exact fp16 emulation per converted tensor; per-layer tables keep their current path. `Embedding` no-alloc fix (bit-identical, lower peak).
- CPU encoding (Gemma 4 12B ~4 min/prompt on 4 GB): profile in M3; bit-identical options (dequantize-once cache when RAM allows, threads) vs opt-in ones.
- GPT-OSS / Ming-Image: GGUF `MoEExperts` op over 3-D expert tensors (M10); Qwen3.5/Gemma 4 vision towers; guard quantized `pos_embed` reads.

### 4.9 Format, arch adapters, tools
- Reader: GGUF v2/v3 little-endian (clear error for big-endian/v1), alignment, bounds and DoS caps, split files, unknown type ids → clear error naming tensor and id, 5-D tensors accepted, per-tensor absolute offset/size; metadata conversions identical to v0.1.3 (strict UTF-8, scalar types).
- QType registry with vendored type table and IQ grids/ksigns (MIT notice): runtime independent of the installed gguf; gguf stays for tools and tests.
- Declarative adapters reproduce every v0.1.3 transform byte-for-byte (keys, dtypes, bytes); one registry feeds the loader, `convert.py` and the `lcpp.patch` arch lists.

### 4.10 Options and new nodes (old nodes unchanged in the interface)
- Options mechanism: options live on the patcher (cloned with it) and are part of its patch identity, so ComfyUI re-loads/re-patches when they differ between clones of one model; they are applied to the GGUF layers on every (re)load/re-patch, and an APPLY_MODEL wrapper sets them per forward for diffusion models. Works for MODEL and CLIP patchers.
- **GGUF Legacy Processing (v0.1.3)**: optional `model` (MODEL) and `clip` (CLIP) inputs, same outputs; everything passing through runs with v0.1.3 processing (E1–E5 reverted).
- **GGUF Backend Options** (MODEL → MODEL): kernel tier, LoRA strategy, memory policy, fast-math opt-ins.
- **GGUF Inspect**: qtypes, sizes, backend, kernel tier per type, placement, pins, active exceptions.

### 4.11 De facto Python API
Root facades keep v0.1.3's symbols, signatures and attributes: node classes in `nodes.py` (MultiGPU looks
up `GGUFModelPatcher` via `UnetLoaderGGUF.__module__`), `GGUFModelPatcher.load(force_patch_weights=…)`,
`mmap_released`, `patch_on_device`, `ops.GGMLOps` with `Linear.dequant_dtype/patch_dtype` class attributes
(writing them feeds the legacy state), `loader.gguf_sd_loader(path, handle_prefix, is_text_model) → (sd,
extra)`, `dequant.dequantize_tensor(tensor, dtype, dequant_dtype)`, `GGMLTensor(tensor_type, tensor_shape,
patches)`, raw-byte `numel()*element_size()`, idempotent module-level patching (Trellis2 imports `ops.py`
twice under another package name).

---

## 5. Milestones

**Global done-criteria (every milestone)**
- G1 Interface: snapshot equal for the six old nodes (only the three new nodes may appear), facade tests and ComfyUI contract tests pass (window ends + master).
- G2 Correctness: kernel goldens bitwise (int views: NaN payload, signed zero); state dicts byte-identical; e2e-quick latents bitwise with identical logged decisions (after R4), except where E1–E5 apply by design — those workflows are bitwise equal to v0.1.3 through the Legacy node.
- G3 No regression: every benchmark config within the noise floor (≤1% at 1024², ≤2% at 512²) or better; peak RSS/VRAM not higher by >2%.
- G4 Claims: "faster/leaner" only with ABBA ≥3 rounds, medians, bootstrap 95% CI of the ratio excluding 1, effect ≥ noise floor (§6).
- Each milestone: PLAN.md numbers table, "what could still be better", commit on `next-0.2`, pre-release tag 0.2.0aN.

| M | Title | Scope | Specific done-criteria | Benchmarks | Size |
|---|---|---|---|---|---|
| M1 | Compatibility harness | Snapshot from ComfyUI's `node_info` (normalize file lists, mirror-check CLIP `type`, normalize `python_module`); widget-restore proof (real-frontend golden exports for city96-era, 0.1.0–0.1.2-era, 0.1.3-era and named variants + positional/named simulation + per-value landing assertions, since validate_prompt converts loosely); facade tests mimicking MultiGPU/KJNodes/Trellis2 with the pack mounted as `ComfyUI-GGUF`; ComfyUI API contract tests; CI: ComfyUI v0.3.68 + v0.46.4 pinned + weekly master, Windows CPU job, gguf 0.13/0.19/master; docs: correct the GPT-OSS claim | All pass on v0.1.3 itself | — | M |
| M2 | Correctness comparators | Kernel goldens from v0.1.3 (every qtype × {native,fp16,bf16,fp32} × {cpu,cuda}, fixed + special corpora); gguf-py reference check bitwise; state-dict comparator (baseline via `git archive 310ad73` → `.cache/baseline`, separate processes) on all local + synthetic files (IQ/TQ/ConvRot/5-D/every TE family/mmproj); layer comparator; TorchCompileModel comparator (v0.1.3 compiled output kept as reference for the Legacy node; accuracy vs fp32 for the default path); LoRA comparator (LoRA, LoHa, LoKr, OFT, BOFT, GLoRA, DoRA, diff/set; strengths 0/neg/>1; stacked; offset keys; bias; CLIP); e2e comparator with R4 double-baseline and decision logging; interop recorders (hooks, ModelMerge, ModelSave, multi-loader dtype leak, safetensors via CLIPLoaderGGUF) capture v0.1.3 behaviour — this settles whether E3 exists | Baseline-vs-baseline identical or classified; harness passes on v0.1.3 | — | L |
| M3 | Bench & profiling + spikes | Reuse the Nov harness (per-pack instances via `--base-directory`, monitor); add ABBA, cool-down/temperature gate, clocks, `/proc/<pid>/io`, torch peak VRAM, fadvise eviction, cgroup memory scenarios, JSON → `bench/results`, compare report; suites: micro, layer, e2e-quick (Anima 512²/1024² ±LoRA, Anima base cfg 4), e2e-full (Qwen-Image 2.1 ±viggle, LTX-2.5 short, MiniMax H3 short, TE load+encode: Gemma 4, Qwen3-VL-8B/32B, Qwen3.5-9B), model switching, > RAM. Spikes: **S1** time attribution (profiler), Anima 512²/1024² eager/compile/dq-bf16; **S2** > RAM read bytes/faults/residency per step, quiet vs constrained; **S3** dynamic-path bit-identity incl. cfg>1 batching under memory pressure; **S4** compat route: Triton vs inductor-emulate (coverage of all 26 types, per-call overhead, compile time); **S5** exact fused LoRA tail prototype | v0.1.3 baseline numbers recorded in both machine states; spike reports in PLAN.md | All suites, baseline only | L |
| M4 | Format core | Lazy safe reader, vendored QType registry, single open per file, tokenizers from lazy arrays, split files, 5-D | State dicts and tokenizer blobs byte-identical on all corpora; fuzzed headers never hang or exhaust RAM | TE load time and peak RSS vs baseline | M |
| M5 | Classic backend, surgical | Restore-on-unload, CPU-side mmap release, offloadable cast protocol for quantized layers, readahead hints (if S2), explicit no-pin policy, `patch_weight_to_device` signature fix, `temp.weight` fix, Embedding no-alloc, duplicate-warning fix, wrapper forwards all args | G2 incl. batching logs; ModelSave of a GGUF model works | Model switching (anon RSS after N switches, time), LTX/MiniMax > RAM (s/step, variance, read bytes), Qwen-Image 2.1 partial offload s/step | M |
| M6 | Options, exceptions E1–E3, Legacy node | Options mechanism (§4.10); per-model `dequant_dtype`/`patch_dtype`/`compile_dequant`; hook LoRA fix (if E3); legacy state recorder + GGUF Legacy Processing node + divergence warning | Affected workflows: default output per spec; through the Legacy node bitwise equal to v0.1.3; warning fires exactly when outputs differ (tested both ways); G1 shows only the new node | Overhead of options plumbing ≤ noise floor | M |
| M7 | Dynamic backend, native | GGUF layout on the new core, file slices (feature-detected, ComfyUI ≥ v0.18), pin policy, row-gather embeddings, LoRA per call, TEs on dynamic if bit-identical; decision gate for the default | Opt-in path bitwise vs classic on e2e-quick + cfg>1 under quiet and constrained memory; gate decision recorded | > RAM LTX/MiniMax: s/step, read bytes, RSS vs v0.1.3 classic and v0.1.3 `dynamic_vram=on` | L |
| M8 | Kernel infra + exact LoRA | Custom-op registration, tracing rule (compat ops by default, reference ops for the Legacy node), self-check gate; fused exact LoRA tail; pinned/resident factors | LoRA comparator bitwise; TorchCompileModel works without graph breaks, accuracy vs fp32 ≥ v0.1.3 compiled; Legacy-node compiled output bitwise equal to v0.1.3 | Anima + turbo LoRA 512²/1024², Qwen-Image + viggle (if fits); compile time | M |
| M9 | Dequant tiers | Compat tier for all 26 types (route from S4), precise tier for `compile_dequant`, v0.1.3 inductor path kept for the Legacy node, CPU improvements if S1/TE profiling shows value | Goldens bitwise (compat); precise ≤ v0.1.3 compiled error vs fp32 | Per-type micro; e2e where S1 predicts a gain | M–L |
| M10 | Arch adapters + registry | Declarative port of every transform; shared registry; GGUF `MoEExperts` for GPT-OSS / Ming-Image; Qwen3.5/Gemma 4 vision towers | Byte-identical state dicts; new archs load and encode (synthetic + real where available) | Load time | L |
| M11 | Backend Options, Inspect, opt-in fast math | Backend Options, Inspect; precise kernels, bypass LoRA with offsets, fused dequant-GEMM, patched-weight cache where it fits | Only new nodes added; defaults unchanged | Quality (PSNR/LPIPS vs exact) + speed/memory per option | L |
| M12 | Tools | `convert.py` on core.format (streaming reads, 5-D via `orig_shape` + ≤4-D storage), shared fingerprints; `lcpp.patch` arch lists generated | Converter output byte-identical to today's for the same input (except the intentional 5-D change, which loads identically); generated patch byte-identical, builds, same quantized output | Convert time/RAM | M |
| M13 | Docs & release | `docs/en/architecture.md` (+ru), compatibility policy, version window, exceptions E1–E5 and the Legacy node, measured claims only, CHANGELOG 0.2.0 (updated per milestone) | Docs reviewed against numbers | — | S |

Order rationale: harness and baseline first; spikes before the bets they gate; then bit-identical wins with
the best evidence (TE load time, RAM on switching/unload, > RAM stability); the exceptions ship together
with the Legacy node that undoes them; dynamic native is the strategic path; kernels after S1 says where
time goes; Backend Options last.

---

## 6. Benchmark protocol (this laptop)
- Machine states (D4): **Quiet** (other apps closed, ≥10 GB available, comparable to the Nov-2026 benchmark) is primary; **Constrained** scenarios via cgroup `memory.max` on the ComfyUI process; the current state is recorded every run. Before quiet-state suites I ask you to close apps.
- ABBA order over ≥3 rounds, fresh server per group, cold runs via `posix_fadvise(DONTNEED)` (works without root here), first step reported separately, warm medians, bootstrap 95% CI of the new/old ratio.
- Thresholds: a claim needs effect ≥1% (1024²) / ≥2% (512²) and a CI excluding 1; regression gate: CI upper bound ≤1.01 / 1.02.
- Recorded per job: GPU clock and temperature, free RAM/VRAM, swap in/out, `read_bytes`, major faults, torch peak VRAM, batching/lowvram/attention/VAE-tiling decisions, TF32 state, flags.
- Clocks cannot be locked (needs root): cool-down gaps and interleaving instead.
- I ask before any suite longer than ~10 minutes, stating duration and RAM needs.

## 7. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Default outputs change for workflows hit by E1–E5 | Divergence warning names the setting and the Legacy node; Legacy node bitwise-tested; CHANGELOG lists every exception |
| ComfyUI internal API churn | Contract tests, feature detection, weekly master CI, version window ends in CI |
| Private aimdo/kitchen APIs (`_comfy_tensor_file_slice`, vbar) | Detect and fall back to v0.1.3 behaviour; minimum versions per feature |
| Bit flips via memory decisions | R2 + decision logging; no default change without the gate |
| Windows untested here | Windows CPU CI; tests on a Windows machine if you have one (not asked yet) |
| ROCm untested | Runtime self-check gate; documented as untested |
| Kernel work without payoff | S1 before M9 |
| Multi-agent runs hitting usage limits | Smaller, sequential agent batches; salvage transcripts |

## 8. Verification
```
GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1 COMFYUI_PATH=~/AI/ComfyUI ~/ai_venv/bin/python -m pytest
COMFYUI_PATH=~/AI/ComfyUI GGUF_TEST_COMPILE=1 ~/ai_venv/bin/python bench/compare.py --determinism
~/ai_venv/bin/python bench/compare.py --comfy ~/AI/ComfyUI --scenarios real_files --real all   # ~35 min, asked
~/ai_venv/bin/python bench/e2e.py --comfy ~/AI/ComfyUI                                        # e2e-quick correctness, ~9 min
~/ai_venv/bin/python bench/mutants.py --comfy ~/AI/ComfyUI                                    # the comparators' own test, 2-3 h, asked
~/ai_venv/bin/python bench/run.py --suite micro --compare baseline
~/ai_venv/bin/python bench/run.py --suite e2e-quick --state quiet --compare baseline   # asked before running
```
Interface check, facade tests and contract tests run inside pytest; numbers land in `bench/results/*.json`
and the milestone table in PLAN.md.

## 9. Decision log
| | Decision | When |
|---|---|---|
| — | Bit-identical to v0.1.3 except `compile_dequant=True`; hybrid memory; wide support with fallbacks; bit-changing features only via new nodes; Triton for NVIDIA + ROCm; branch `next-0.2`; ask before long benchmarks; full tools redesign | Round 1 (rev 1) |
| D1 | Native-first architecture (B) | Review round |
| D2 | Output-changing v0.1.3 quirks are fixed in the old nodes (E1–E3); a new node restores v0.1.3 processing | Review round |
| D3 | New kernels are used under `torch.compile`; TorchCompileModel output may change in the last bits (E4) | Review round |
| D4 | Benchmarks: quiet machine state primary + cgroup-constrained scenarios | Review round |
| D5 | Legacy node = pass-through "GGUF Legacy Processing (v0.1.3)" (optional MODEL and CLIP) + divergence warning; it also reverts E4/E5 | Review round |
| D6 | Freeze the de facto Python API behind root facades, with tests | Review round |
| D7 | Support ComfyUI v0.3.68 → latest | Review round |
| D8 | GPT-OSS / Ming-Image MoE encoders in M10; docs corrected in M1 | Review round |
