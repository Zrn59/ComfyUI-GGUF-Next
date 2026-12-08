# ComfyUI-GGUF-Next 0.2 — redesign plan, rev 2 (after independent review, all decisions folded in)

Approved 2026-12-03. Work happens on branch `next-0.2`, one commit per milestone. The decision log is in §9.

## Progress

| M | Status | Result |
|---|---|---|
| M1 Compatibility harness | **done** | see below |
| M2 Correctness comparators | **done** | see below |
| M3 Bench & profiling + spikes | **done** | see below |
| M4 Format core | **done** | see below |
| Embedding RAM fix (from M5) | **done** | see below |
| M8 Kernel infra + exact LoRA | **done** | see below |
| M9 Dequant tiers (CUDA compat tier) | **done** | see below |
| M5 Classic backend, surgical | **done** | see below |
| M6 Options, exceptions, Legacy node | **done** | see below; E4 not taken (D10) |
| M7 Dynamic backend: file slices | **done** | see below; dynamic stays opt-in (D11) |
| M10 Arch registry, MoE text encoders, vision towers | **done** | see below |
| M11 Backend Options, Inspect | **done** | see below |
| M12 Tools | **done** | see below |
| M13 Docs & release | **done** | see below |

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

### M3 — bench & profiling + spikes (done 2026-12-07)

What was built:
- `bench/run.py`: two sides (default 0.1.3 from git as A, this checkout as B) run a suite in ABBA order over
  rounds. The report gives per-case medians and the B/A ratio as the geometric mean of the per-round ratios,
  with a bootstrap 95% CI over rounds (`bench/stats.py`).
  - Verdict "better"/"worse" only when the CI excludes 1 and the effect reaches both the floor and the
    round-to-round spread of either side (G4); the G3 gate passes when the CI's upper bound stays within
    1 + that threshold. `--report` recomputes the verdicts from the stored per-round values.
  - Every job's saved latent is compared bit for bit across all runs of both sides (R4: in an A/A run, which
    jobs are deterministic across fresh servers).
  - States: `quiet` refuses to start below 10 GiB available; cgroup limits `ram8/ram6/ram4` (±swap) through
    `systemd-run --user --scope`.
  - Before every group: a cool-down gate (GPU ≤ 60 °C).
  - Recorded per run: available RAM, swap, load, AC power, CPU governor, GPU clocks, temperature and other
    GPU processes.
  - Results go to `bench/results/*.json`, raw logs, monitor series and outputs to `.cache/bench/`.
- `bench/comfy_server.py` (ported from the November harness): a throwaway instance per server, page-cache
  eviction (`posix_fadvise`, checked with `fincore`), the cgroup scope, and a 250 ms monitor. The monitor
  records GPU memory, clock, temperature and power; the server's RSS anon/file, swap and read bytes; system
  MemAvailable, swap traffic, major faults and memory pressure; and the cgroup's memory. Anonymous memory is
  reported as RssAnon + VmSwap: RssAnon alone varied by 10–60% between identical runs under pressure.
- `bench/perf_nodes`: a probe inside the server. It records per-step times (a sampler's first step includes the
  model load) and torch peak VRAM per prompt. Its profiler mode labels `gguf.dequant` and
  `lora.calculate_weight` and attributes from the raw events: GPU busy time, and per range the kernel time
  launched inside it, its GPU-side span and its CPU time; whole prompts for text encoders. It also has the
  conditioning-cache and latent-saving nodes the video suites need.
- `bench/micro.py`: micro (every quantized type's dequantization, CUDA 16M / CPU 8M elements) and layer (GGUF
  Linear at Anima's shapes, 1024/4096 tokens, Q4_K/Q5_K/Q6_K/Q8_0, ± rank-32 LoRA). One fresh process per side;
  CUDA events; a GPU warm-up before measuring; case order shuffled per round (the same for both sides of a
  round); SM clock and temperature recorded per case; test weights cached.
- `bench/suites.py`: `e2e-quick` (Anima Q4_K_M 512²/1024², ± turbo LoRA, cfg 4), `e2e-qwen` (Qwen-Image 2.1
  ± viggle r256), `te` (Gemma 4 12B, Qwen3-VL-8B/32B, Qwen3.5-9B: load + encode), `te-cpu` (Gemma 4 12B on
  the CPU), `switch` (Anima ↔ Qwen-Image 2.1), `ltx` / `minimax` (larger than RAM, from a conditioning encoded
  once), and the spike suites `s1`, `s1-te` (profiles), `s3`, `s3-vram` (dynamic vs classic bitwise).
- `bench/check_suites.py`: every job through ComfyUI's own `validate_prompt` without running it (60 jobs
  valid). `bench/m3_baselines.sh` runs all server baselines in order (~4 h here). `tests/test_bench.py` tests
  the statistics, the spread rule, the anonymous-memory metric, the step timing and the runner's helpers.

Noise floor, measured: 0.1.3 against 0.1.3 (the runtime code is unchanged, so every difference is noise).
Micro and layer: quiet state, 5 rounds; server suites: 3 rounds. False verdicts with the final floors:
| Suite | Comparisons | Largest A/A deviation | False verdicts: floors only → with the spread rule |
|---|---|---|---|
| micro, CUDA | 78 | 0.8% | 0 → 0 |
| micro, CPU, first design (2M elements, median of 20 calls, all 12 threads) | 78 | 46% | 16 → 0 |
| micro, CPU, final (8M elements, minimum of 15 calls, 6 threads) | 78 | 5.8% | 0 → 0 (6 at a 2% floor) |
| layer, CUDA (GPU warm-up, shuffled order) | 48 | 2.3% | 0 → 0 |
| e2e-quick, quiet | 66 | s/step 0.10%; first step 1.5% | 1 → 0 |
| e2e-quick, 4 GiB cgroup | 66 | s/step 0.22%; first step 6.8%; nvidia-smi peak 15% | 1 → 0 |
| e2e-qwen | 18 | s/step 0.26%; cold first step 17% | 1 → 0 |
| switch | 72 | s/step 0.22%; disk reads 21%; anonymous RAM after a switch 44% | 3 → 0 |
| te | 42 | wall 13% | 6 → 0 |
| te-cpu (2 rounds: no verdicts) | 12 | wall 8.5% | — |
| MiniMax; LTX in the 8 GiB cgroup (s/step from the job records) | 2; 2 | 1.7%; 1.8% | — |

- Steady step time is the stable metric: A/A within 0.26% in every server suite, so the 1%/2% floors are
  conservative there. First step, wall time, disk reads and anonymous RAM after model switches move by 2–60%
  between identical runs.
- Floors fixed from these runs: 2% for CUDA micro/layer, 512² and memory, 1% for 1024² and video, 5% for CPU
  micro, 10% for disk reads; plus the spread rule. With three rounds the CI excludes 1 whenever all rounds lean
  the same way, which an A/A run does one time in four: the floors alone gave 12 false verdicts in the server
  suites, the spread rule none.
- torch's peak VRAM is exact between runs (0.00%); nvidia-smi's peak varies by up to 32% in a cgroup, so VRAM
  claims use torch's peak.
- The first layer run, before the warm-up and the shuffle, had 12–21% outliers in the first process (GPU still
  in its idle clock state) and in the last cases (the GPU heating up).

Baselines (0.1.3; medians of 6 fresh servers, both sides being 0.1.3):

Anima Q4_K_M, 8 steps (`e2e-quick`), quiet state:
| Job | s/step | first step, s | wall, s | torch peak VRAM, MiB | anonymous RAM peak, MiB |
|---|---|---|---|---|---|
| 512² (cold: loads, reads 2.4 GiB) | 0.611 | 1.80 | 8.3 | 1449 | 2728 |
| 512², warm | 0.615 | 0.60 | 5.0 | 1449 | 2730 |
| 1024² | 1.682 | 1.52 | 13.7 | 1558 | 3168 |
| 1024² + turbo LoRA | 1.980 | 3.02 | 17.2 | 1668 | 4051 |
| 512² + turbo LoRA | 0.913 | 0.98 | 7.5 | 1559 | 3946 |
| 1024², cfg 4 (cond + uncond batched) | 3.082 | 3.45 | 25.6 | 1737 | 4053 |

In the 4 GiB cgroup: the same s/step (within 0.2%) and torch peak VRAM; anonymous RAM peaks at 1.5–2.8 GiB
(quiet: 2.7–4.1 GiB).
Every Anima latent is identical in all 6 runs of each job.

Qwen-Image 2.1 Q4_K_M (3.9 GiB, partly loaded on 4 GB) at 1024², 8 steps, quiet:
- Cold first job: 6.01 s/step, first step 12.1 s, wall 70 s, torch peak 2535 MiB; reads 10.5 GiB (text
  encoder, model, VAE). Identical latents in all 6 runs.
- The warm second job runs out of VRAM, in every run. ComfyUI loads 2316 MB of the model instead of 2138 MB
  (more VRAM is free once the text encoder is not run again); dequantizing an offloaded Q4_K layer then finds
  53 MiB free. ComfyUI unloads everything. The next job (viggle LoRA) loads 2051 MB and runs out again; the one
  after loads 1723 MB and works (7.95 s/step). 0.1.3's dequantization reserve does not cover a partly loaded
  model's offloaded layers → M5.
- The job after the second out-of-memory is not reproducible: 4 different latents in 6 runs (up to 9.0
  apart, mean |x| 3.7), with identical load decisions. What an out-of-memory error leaves behind is
  investigated in M5; until then the job is classified non-deterministic.

Text encoders (`te`, CLIPLoader (GGUF) + CLIPTextEncode; first job loads and encodes, second encodes again):
| Encoder | file | load + encode, s | encode, s | torch peak VRAM, MiB | anonymous RAM peak, GiB |
|---|---|---|---|---|---|
| Qwen3-VL-8B UD-Q4_K_XL | 4.8 GiB | 13.3 | 3.0 | 528 | 3.8 |
| Qwen3-VL-32B UD-Q2_K_XL (MiniMax H3) | 8.9 GiB | 20.3 | 10.7 (re-reads 6.9 GiB) | 1352 | 4.3 |
| Qwen3.5-9B Q4_K_M | 5.3 GiB | 20.0 | 2.8 | 341 | 6.6 |
| Gemma 4 12B Q5_K_M (LTX-2.5), GPU | 8.9 GiB | runs out of VRAM | — | — | — |
| Gemma 4 12B Q5_K_M, CPU (`te-cpu`, 2 rounds × 2 sides) | 8.9 GiB | 104 | 103 | — | 8.1–8.8 |
- Loading costs 10–17 s per encoder on the GPU (first minus second job): M4's lazy reader targets this. On the
  CPU, Gemma's second encode is as slow as the first: every encode dequantizes every weight again.
- Every encoder's output is identical in all runs.
- Gemma 4 12B on the GPU: ComfyUI loads it with 1.3 GB usable and every weight offloaded, and the
  dequantization of one tensor asks for 735 MiB with 60 MiB free. Every run, both jobs → M5.

Model switching (`switch`: Anima 512² and Qwen-Image 2.1 512² alternately, 4 times each):
- Every switch reads the other model again (Anima 2.4 GiB; Qwen-Image 4–10 GiB).
- Anonymous RAM after each Anima job grows 1.52 → 1.63 → 2.20 → 2.99 GiB, after each Qwen-Image job 3.46 →
  3.52 → 3.99 → 4.77 GiB (medians; +1.3–1.5 GiB over three switches) → M5 (restore-on-unload).
- After the first switch Anima's steps are 1.3% slower (0.614 → 0.622 s/step, in all 6 runs), and torch's
  peak VRAM during its run is 700 MiB higher (1449 → 2145 MiB): part of Qwen-Image stays on the GPU.

Spike S1, where a step's time goes (`s1`: Anima Q4_K_M, sampler steps 3–5 under the profiler; `s1-te` below).
Per step; dequantization and LoRA as the kernel time launched inside `gguf.dequant` / `lora.calculate_weight`:
| Job | s/step | GPU busy | dequantization | LoRA math |
|---|---|---|---|---|
| 512², eager (0.1.3 default) | 0.617 | 98% | 0.356 s (58%) | — |
| 1024², eager | 1.691 | 99% | 0.317 s (19%) | — |
| 512² + turbo LoRA | 0.944 | 95% | 0.307 s (33%) | 0.288 s (31%) |
| 1024² + turbo LoRA | 1.999 | 98% | 0.308 s (15%) | 0.289 s (14%) |
| 512², TorchCompileModel | 0.357 | 99% | fused by inductor: ~0.046 s | — |
| 1024², TorchCompileModel | 1.374 | 100% | ~0.046 s | — |
| 512², `dequant_dtype=bfloat16` | 0.582 | 98% | 0.357 s | — |
| 1024², `dequant_dtype=bfloat16` | 1.635 | 99% | 0.302 s | — |
- The GPU is 95–99% busy in every job: the steps are GPU-bound (the CPU waits on a full launch queue), not
  launch-bound. Faster dequantization kernels therefore shorten the step directly.
- 0.1.3's eager dequantization costs 0.31–0.36 s per step whatever the resolution (454 calls, ~13
  elementwise kernels each): 58% of a 512² step, 19% of a 1024² step. Inductor's fused kernels do the same work
  in ~0.046 s (7.8× less). With S4's exact compat tier at that speed, the default path would drop to about
  0.31 s/step at 512² (−50%) and 1.42 s/step at 1024² (−16%): an estimate to measure in M9, not a claim.
- The LoRA math costs 0.29 s per step (31% at 512², 14% at 1024²); S5's fused tail halves its elementwise part.
- This contradicts the November benchmark's reading that kernel speed does not reach the step (`compile_dequant`
  gave −0.7% at 1024² there). That setting compiles each dequantization call on its own; why it gained so little
  is part of M9.
- Every profiled latent matches its unprofiled run (the profiler does not change the bits).
Gemma 4 12B on the CPU (`s1-te`, whole prompts profiled): 103 and 107 s per prompt. Dequantization takes 47
and 54 s of it (46% and 51%), the matmuls 40 and 44 s, attention 2 s. Inside the dequantization the time goes to
bitwise unpacking (`bitwise_and` 19 s, shifts 7–8 s) and dtype copies (12–14 s). An exact, faster CPU
dequantization could take up to half of every CPU encode away; that is M9's CPU target.

Spike S2, models larger than RAM (`ltx`, `minimax`):
| LTX-2.5 Q4_K_M (14.6 GiB) on 15 GiB RAM, 640×352×97, 8 steps | s/step | read per job | page faults |
|---|---|---|---|
| quiet, first job of a server | 14.7–30.0 (median 16.8) | 47–55 GiB | ~100–400 KiB read per fault, 300–700 MB/s; GPU 60–95% busy |
| quiet, second job | 47–65 (median 61) | 30–32 GiB | ~4 KiB per fault: 10–20 000 faults/s, 40–80 MB/s; GPU mostly idle |
| 8 GiB cgroup, both jobs | 17.1–17.5 | 89–97 GiB (the whole model every step) | 1–7 MiB per fault, 620–710 MB/s; GPU 50–80% busy |
- With most of the model in the page cache, the second job is 3.5× slower than with none of it. Most of the
  model is still mapped from the first job, so the only faults are on pages evicted in between: all misses.
  Linux counts mmap misses per open file and stops reading around faults once misses outnumber hits by about a
  hundred (`MMAP_LOTSAMISS`); every fault then reads a single 4 KiB page. That is the likely mechanism, and the
  numbers fit it. In the cgroup the whole file is evicted every step, every access faults, and read-around
  stays on.
- The quiet state's first jobs vary 2× between identical servers (14.7–30 s/step): how much of the file the
  page cache keeps depends on what else is in RAM.
- MiniMax H3 Q4_K (10.6 GiB, stays in the page cache after the first job): first job 9.2–9.4 s/step
  (reads 14–22 GiB), second 8.84–8.94 s/step (reads 0.1–0.3 GiB). A/A within 1.7%.
- → M5: keep read-ahead on for the weight mapping (`madvise(MADV_SEQUENTIAL)` bypasses the miss counter) or
  read the next layers' byte ranges ahead explicitly (`MADV_WILLNEED`, large `pread`s). Target: the second job
  at the cgroup's 17 s/step or better, and less variance in the first. M7: aimdo's file streaming does not
  fault at all.
- The LTX and MiniMax latents of this batch were not saved: the save node wrote into an output folder ComfyUI
  creates lazily (fixed). Their step timings are complete; bitwise A/A for the video jobs comes with M5's runs.

Spike S3, the dynamic VRAM path (`dynamic_vram=on`) against the classic one (`s3`, `s3-vram`):
- Anima 512² cfg 1, 1024² cfg 4 (cond + uncond batched on both paths) and 1024² + LoRA: bit-identical, with
  identical batch shapes, in the quiet state and in the 4 GiB cgroup. Speed equal within one round's noise.

Under VRAM pressure (`s3-vram`, quiet state, 4 steps):
| Case | classic | dynamic | latents |
|---|---|---|---|
| Anima 1536², cfg 4 | cond and uncond one at a time; 8.27 s/step | batched together; 7.90 s/step | **different**: 99.8% of the elements, max \|Δ\| 3.6 (mean \|x\| 1.5) |
| Anima 2048², cfg 4 | one at a time; 18.21 s/step | one at a time; 18.13 s/step | identical |
| Qwen-Image 2.1 1024², cfg 1, partly loaded | 6.02 s/step; torch peak 2519 MiB; anonymous RAM 4.9 GiB | 5.68 s/step; 1938 MiB; 8.1 GiB | identical |
| Qwen-Image 2.1 1024², cfg 2.5 | one at a time; 12.10 s/step; 5.8 GiB | one at a time; 11.79 s/step; 9.8 GiB | identical |
- The dynamic path evicts weights on demand, so ComfyUI's batching check (memory_required × 1.5 < free VRAM)
  sees more free memory and batches cond and uncond where the classic path does not. Where the batch is the
  same, the two paths match bit for bit; where it differs, the whole image differs.
- Dynamic was 1–5% faster per step and used 3.2–4.0 GiB more anonymous RAM with Qwen-Image. These are single
  runs with the dynamic job second in the same server, so not claims.
- → M7's gate: dynamic can become the default only if it makes the classic path's batching decision (for
  example by answering ComfyUI's free-memory question during sampling as the classic path would) or as a
  documented exception. Its RAM cost on a 15 GB machine is part of that decision.

Spike S5, exact fused LoRA tail (`bench/spikes/s5_lora_tail.py`): one Triton kernel for
`weight += ((strength * alpha) * lora_diff).type(weight.dtype)`. It keeps the fp32 multiply, the rounding to
the weight dtype and the rounded add, with FMA fusion off.
- Bitwise: 72/72 cases equal to ComfyUI's expression (bf16/fp16/fp32 weights, strengths 1/0.7/−1/2.5, four
  alpha/rank values, ordinary and extreme values: huge, tiny, inf, signed zeros).
- Speed, RTX 3050 Laptop: the tail 1.83 → 0.73 ms on a 16.8M-element weight (2.5×); the whole LoRA
  application (cuBLAS matmul + tail) 2.28 → 1.18 ms (1.9×); 0.59 → 0.31 ms on 4.2M elements.
- The layer suite shows what it attacks: with a rank-32 LoRA, a quantized Linear costs +2.45 ms per 16.8M
  weight elements on every forward, whatever the quant type or the token count (+20% at 4096 tokens, +45–76%
  at 1024), i.e. ~165 GB/s of elementwise traffic. Fusing it is exact, so M8 can make it the default.

Spike S4, compat kernel route (`bench/spikes/s4_compat_route.py`): 0.1.3's block functions compiled by inductor
with `emulate_precision_casts=True`, against the eager kernels, all 25 quantized types × 4 compute dtypes ×
sane/random/special blocks, the block count dynamic as in 0.1.3.
- Bitwise: emulate 100/100 identical, NaN payloads and signed zeros included. 0.1.3's default compile 56/100.
- Speed: emulate median 5.8× faster than eager (0.92–32×), default compile 5.2×. Emulate takes the same time
  as the default compile in the median (ratio 1.02), but up to 3.9× longer in some bf16-compute cases (Q4_K
  bf16: eager 2.12 ms, emulate 2.31, default 0.60).
- First-call compile: ≤ 1.7 s per type and dtype.
- Decision for M9: inductor with `emulate_precision_casts` is the compat tier (exact for every type, no
  kernel to write). Hand-written Triton kernels only where emulation loses the speed.

What the baselines change in the plan:
- Kernels carry the largest measured speed potential of the default path: dequantization is 58% of a 512²
  step, the GPU is saturated, and S4 gives an exact route at inductor's speed. M8/M9 (exact compat dequantization
  and the fused LoRA tail, both bit-identical in eager mode) could move up to right after M4. E4 (the new kernels
  under `torch.compile`) still needs M6's Legacy node first. Decided after M3: kernels first (§9 D9).
- M5's targets now each have a reproduction in these suites: the Qwen-Image warm-run out-of-memory error
  (dequantization reserve for offloaded layers), Gemma 4 12B on the GPU (a 735 MiB dequantization), the
  non-reproducible run after an out-of-memory error, RAM growth on switching, and > RAM read-ahead (3.5× on
  LTX's second run). Any reserve change moves memory decisions (R2), so each fix must show identical batching
  wherever 0.1.3 did not fail.
- M4: text-encoder loads cost 10–17 s on top of the encode; the lazy reader is measured against that.
- Speed claims use the steady s/step (A/A ≤ 0.26%). First step, wall time, disk reads and RAM after switches
  are reported with their spreads.

What could still be better:
- Only `ram4` (Anima, S3) and `ram8` (LTX) of the cgroup states ran; Qwen-Image, the encoders and switching
  ran in the quiet state only. The `-noswap` states are untested.
- Three rounds are enough with the spread rule, but a claim close to its floor needs five.
- The out-of-memory cases (Qwen-Image's warm job, Gemma 4 12B on the GPU) and the non-reproducible job after
  one are 0.1.3 behaviour on this 4 GB GPU; they need their own reproductions in M5 before any fix.
- LTX/MiniMax bitwise A/A (above), and a profile of a > RAM step (where the 4 KiB faults stall).
- Two items M2 left for M3 are still open: ComfyUI's global `--disable-dynamic-vram` mode (S3 switched the
  loader's `dynamic_vram` option only), and an e2e job with a LoRA on a GGUF text encoder (no local LoRA has
  text-encoder keys).
- `bench/m3_baselines.sh` pipes the runner through `grep`, which buffered the job lines of the log until a
  suite ended (fixed with `--line-buffered`).
- One laptop: RTX 3050 4 GB, NVMe on btrfs. Windows, AMD and HDDs are unmeasured.

### M4 — format core (done 2026-12-07)

What was built:
- `gguf_next/format/reader.py`: `GGUFFile`, a GGUF reader on one read-only memory map per file.
  - The header is parsed with `struct`. Scalars are decoded at once; strings and arrays only when asked for
    (`Field.value()`, `.strings()`, `.numbers()`, `.array()`). Tokenizer arrays are skipped, not decoded.
  - Tensors are the numpy views gguf-py's `GGUFReader` hands out (same dtype, shape, numpy class, read-only flag
    and byte offset), so the loaders' state dicts don't change. `Field.types` is gguf-py's `ReaderField.types`.
  - Every count, length and offset is checked against the file size before use. Counts are capped (1M keys,
    1M tensors, 8 dimensions, 2^48 per dimension), and so is the walk over strings and nested arrays (16M per
    file). Errors are `GGUFError` (a `ValueError`) and name the file and what is wrong.
  - Split models (llama.cpp's `gguf-split`, `name-00001-of-00003.gguf`): the first part opens all parts and
    checks `split.no`, `split.count` and `split.tensors.count`; another part raises an error naming the first.
  - Refused with a clear error: big-endian files (gguf-py parsed their headers, but 0.1.3 then read the tensors
    wrong), version 1, unknown tensor types, truncated files. Accepted: tensors with up to 8 dimensions.
  - No reference cycles: a dropped `GGUFFile` is freed at once, and the mapping lives exactly as long as the
    tensors made from it (Windows can't replace a mapped file).
- `gguf_next/format/qtypes.py`: ggml's 34 type ids and block sizes (gguf-py 0.19's list). A type is handed out
  as the installed gguf-py's enum member when gguf-py knows the id, else as the vendored member (both IntEnums,
  equal and hashing alike). Types only a newer gguf-py knows (master's Q2_0, F8_E4M3) come from gguf-py.
- `gguf_next/format/iq_tables.py`: the IQ quants' sign table and codebook grids, in gguf-py's hex format.
- `loader.py`: every read goes through `GGUFFile`. `gguf_clip_loader` opens the file once for the state dict,
  the tokenizer rebuild and the metadata (0.1.3 opened Gemma, T5 and Mistral encoders twice). The metadata
  helpers (`get_field`, `get_list_field`, `get_orig_shape`, `get_gguf_metadata`) still accept a gguf-py
  `GGUFReader`, which ComfyUI-Trellis2-GGUF passes. Tokenizer blobs are built with `torch.frombuffer` instead of
  `torch.ByteTensor(list(bytes))` (the same tensor). `dequant.py`, `ops.py` and `dynamic.py` take sizes and IQ
  tables from `gguf_next/format`; gguf-py is imported only for the numpy fallback of a type without a kernel.
- Tests:
  - `tests/test_format.py` (no ComfyUI): the tables against gguf-py; every field and tensor against gguf-py's
    reader on hand-built files (all value types, empty and nested arrays, 0-D and 5-D tensors, alignment 64) and
    on gguf-py writer output; split models; 21 kinds of damaged or unsupported file; hostile headers; 3,000
    fuzzed headers; no reference cycles; the reader and kernels without gguf-py installed (IQ and MXFP4 values
    bit for bit).
  - `tests/test_loader.py`: a split model through the loader, the metadata helpers with both readers, one open
    per text encoder, tokenizer bytes.
  - The tests now import the pack as `gguf_pack` (the name `gguf_next` belongs to the core package), and
    `tests/test_dequant.py` loads `dequant.py` through a stub package, still without ComfyUI.
- `bench/run.py --suite load` (`bench/micro.py`): GGUF to state dict for every local text encoder and two
  diffusion models, cold then warm, with the process's anonymous RAM at its peak and with the state dict loaded.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 239 passed, 1 expected failure. Includes the comparison with 0.1.3 on CPU and CUDA (kernels, the state dicts of the 29 synthetic files, layers, LoRA, compile, interop, nodes): identical | 5 min 23 s |
| Reader against gguf-py's `GGUFReader` on all 14 local GGUFs: every field (order, types, values) and every tensor (type, shape, dtype, numpy class, byte offset) | identical. Open: 1–108 ms here, 0.02–18.2 s with gguf-py | — |
| `bench/compare.py --scenarios real_files --real all` (CPU): all 11 local files, 70.9 GB, 10,246 tensors, 121 dequantized samples, the tokenizer.json rebuilt for Gemma 4 E2B | identical | 13.5 min (0.1.3 453 s, this code 349 s) |
| `load` suite, 3 rounds (below) | text encoders 4.5–20× faster, 0.05–0.48 GiB less RAM after the load | 11 min |
| `te` suite, 3 rounds: load + first encode in a fresh ComfyUI server, then a second encode | conditionings identical to 0.1.3 in 6 of 6 runs, the same memory decisions. Load + encode: Qwen3-VL-8B 13.41 → 6.23 s, Qwen3-VL-32B 20.89 → 13.18 s, Qwen3.5-9B 20.98 → 9.52 s (all "better"); the second encode, torch and GPU peaks: same. Gemma 4 12B runs out of VRAM on both sides in every run, as in M3 (M5) | 18 min |

GGUF to state dict (`bench/run.py --suite load`; median of 3 rounds, 0.1.3 → this code; RAM = the process's
anonymous memory above its level before the load; every speed and RAM change listed is a verdict, the LTX encoder
is "same" in every metric):
| File | Cold | Warm | RAM peak | RAM after |
|---|---|---|---|---|
| Gemma 4 E2B (llama.cpp layout, tokenizer.json rebuilt) | 41.41 → 2.02 s | 41.17 → 1.96 s | 2539 → 2071 MiB | 1328 → 839 MiB |
| Qwen3.5-9B | 15.09 → 3.36 s | 14.21 → 2.63 s | 5410 → 5082 MiB | 3753 → 3533 MiB |
| Qwen3-VL-8B + mmproj | 8.61 → 1.12 s | 8.41 → 0.95 s | 3142 → 3097 MiB | 1250 → 1197 MiB |
| Qwen2.5-VL-7B + mmproj | 8.67 → 1.31 s | 8.16 → 0.88 s | 2965 → 2719 MiB | 1538 → 1352 MiB |
| Qwen3-VL-32B + mmproj (MiniMax H3) | 8.57 → 1.35 s | 8.65 → 1.21 s | 4087 → 3893 MiB | 1704 → 1491 MiB |
| Gemma 4 12B for LTX-2.5 (ComfyUI layout) | 4.52 → 4.20 s | 2.19 → 2.08 s | 6931 → 6961 MiB | 1934 → 1924 MiB |
| LTX-2.5 22B (UNet loader) | 0.34 → 0.13 s | 0.35 → 0.10 s | — | — |
| Anima (UNet loader) | 0.06 → 0.03 s | 0.05 → 0.02 s | — | — |

Where the rest of a load goes now (profile of a warm Gemma 4 E2B load): the Gemma 4 tokenizer rebuild 1.8 s
(decoding 778k tokenizer strings 0.8 s, building its tokenizer.json 1.0 s), dequantizing the token embedding to
fp16 0.7 s, opening the file 0.24 s.

What could still be better:
- Token embeddings of 64k+ rows are dequantized to fp16 at load in one piece, with temporaries of several bytes
  per element: the LTX Gemma 4 12B peaks at 6.9 GB of anonymous RAM for a 2 GB table. Done right after M4 (next
  section).
- The Gemma 4 tokenizer rebuild is now most of that load (1.8 of 2.8 s); the strings could be decoded in bulk, or
  the rebuilt tokenizer cached per file within a session.
- Parts 2..n of a split model still appear in the node lists; picking one gives an error naming the first part.
- `tools/` still reads with gguf-py (M12).
- Windows: the mapping is the same `np.memmap` gguf-py uses, but nothing ran on Windows yet (CI job).
- The failing Gemma 4 12B job varies a lot before its out-of-memory error (47–89 s, a 3250 or 3730 MiB VRAM peak)
  in 0.1.3 against itself too; the `te` suite therefore has no load time for it until M5 fixes the error.

### Embedding RAM fix (from M5, done 2026-12-07)

Pulled forward from M5 at your request after M4's load benchmark showed the peak.

What was built:
- `dequant.dequantize_table(tensor, dtype)`: `dequantize_tensor` for a large 2-D table, 16M elements (a few thousand
  rows) at a time into one preallocated output. Same values: every quant block decodes on its own and a row is
  whole blocks. The whole table still goes through `dequantize_tensor` while `compile_dequant` is on, since 0.1.3
  runs the first call per type eagerly and the rest compiled, and chunks would mix the two. The same applies to
  tables of 16M elements or less, and to layouts other than plain rows.
  - Before the chunks: one parallel pass over the raw blocks (`max()`), so pages of a file not yet in the page
    cache come in long sequential runs as in the whole-table path. Without it, chunks made a cold LTX encoder load
    0.4–0.7 s slower. `madvise(MADV_WILLNEED)` on the range did not help (4.24–4.30 s against 3.95–4.02 s whole).
  - After the chunks: `malloc_trim(0)` (glibc). The chunks' temporaries come from the heap, which kept 40–240 MiB
    after the load without it.
  - Chunk size: 16M elements is fastest. 4M and 8M pay per-chunk overhead (Qwen3-VL-8B table, warm: 1.11–1.26 s
    and 1.03–1.10 s against 0.92–1.00 s). 64M and 128M fault in fresh mappings for every chunk's temporaries
    (LTX table: 2.53–2.87 s against 2.0 s).
- `loader.gguf_clip_loader` uses it for the five load-time embedding dequantizations.
- `tests/test_dequant.py`: every type and output dtype (fp16, bf16, fp32) chunked against whole, bit for bit, with
  3-row chunks and a short last chunk; with `compile_dequant` on, the whole table goes to `dequantize_tensor`.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| LTX Gemma 4 12B table alone (1G elements, Q5_K → fp16), fresh process, 2 runs per mode | identical bytes; peak +6914 → +2006 MiB (result 1920 MiB); 2.3 → 2.0 s | — |
| `bench/compare.py --scenarios real_files --real all` (CPU) | identical on all 11 local files, whose seven text encoders all have their embedding dequantized in chunks | 6 min (0.1.3 cached) |
| Full suite, CUDA + compile | 240 passed, 1 expected failure | 5 min 21 s |
| `load` suite against M4 (`--sides 8cb2968,.`), 3 rounds, final version | below | 3.5 min |

GGUF to state dict, M4 → this (median of 3 rounds; RAM peak = anonymous memory above its level before the load):
| File | RAM peak | RAM after | Cold | Warm |
|---|---|---|---|---|
| Gemma 4 12B for LTX-2.5 | 6956 → 2083 MiB | same | 3.99 → 3.88 s (same) | 2.00 → 1.78 s (same) |
| Qwen3-VL-32B + mmproj | 3892 → 1598 MiB | same | 1.32 → 1.53 s (worse) | 1.18 → 1.31 s (worse) |
| Qwen3-VL-8B + mmproj | 3101 → 1319 MiB | same | 1.09 → 1.06 s (same) | 0.97 → 1.07 s (worse) |
| Qwen2.5-VL-7B + mmproj | 2704 → 1352 MiB | same | 1.23 → 1.40 s (same) | 0.84 → 1.00 s (worse) |
| Qwen3.5-9B | 5086 → 3614 MiB | same | 3.09 → 3.11 s (same) | 2.46 → 2.56 s (same) |
| Gemma 4 E2B | 2075 → 906 MiB | 841 → 798 MiB (same; warm: better) | 2.06 → 2.16 s (same) | 1.94 → 2.04 s (same) |

Every RAM peak is "better". The first version, without the read pass and the trim
(`bench/results/load-quiet-20261207-090713-table-chunks.json`), was 0.2–0.7 s slower on cold loads and held up
to 240 MiB more afterwards.

What could still be better:
- The Qwen-VL tables (151k rows × 3.5–5k) load 0.1–0.2 s slower than in M4 (still 6–8× faster than 0.1.3): every
  chunk is copied into the output, 1.2–1.5 GB in all. M9 can let the kernels write into a given output.
- The heap trim is glibc-only; on Windows and macOS the chunks' freed temporaries stay with the process allocator.

### M8 — kernel infrastructure + exact LoRA (done 2026-12-07)

What was built:
- `gguf_next/kernels/dispatch.py`: the tracing rule and the self-check gate for every fast kernel to come.
  - While torch.compile traces, the reference ops (D9): compiled graphs stay 0.1.3's until M6.
  - Before a kernel first runs on a device for a dtype, a probe runs it next to the reference: ordinary values and
    every special weight value (inf, NaN, signed zero, subnormals, extremes) against every special input, under
    scales from 0 and −0 to an fp32 overflow and −inf, with a ragged last block. Any mismatch, or a kernel that
    can't be built or launched, means the reference for that device and dtype for the session, with one warning.
    A kernel that fails after passing turns off the same way, and that call uses the reference.
  - Triton is imported only when a kernel is first built, so ComfyUI's start-up doesn't pay for it.
- `gguf_next/kernels/lora_tail.py`: one Triton kernel for ComfyUI's LoRA tail,
  `weight += ((strength * alpha) * lora_diff).type(weight.dtype)`. It keeps the fp32 product (the scalar rounded
  to fp32), the rounding to the weight's dtype and the fp32 add rounded back, with FMA contraction off.
- `gguf_next/kernels/lora.py`: `calculate_weight`, a drop-in for `comfy.lora.calculate_weight`.
  - A patch takes the fused tail only when ComfyUI would end it in that exact expression: a `LoRAAdapter` (not a
    subclass) without DoRA scale, mid weight or reshape; no offset, function or `strength_model`; numeric strength
    and alpha; an fp32 intermediate; a contiguous fp16/bf16/fp32 CUDA weight; the gate open.
  - The factors are cast and multiplied by the same ComfyUI and torch calls as in `LoRAAdapter`. Every other patch
    goes to ComfyUI's function on its own, in order.
  - Used by `ops.GGMLLayer.get_weight` (classic path) and `nodes.GGUFLoraPatch` (dynamic VRAM path), the two
    places a GGUF weight gets its LoRA on every forward. ComfyUI v0.3.68 has the same `LoRAAdapter` math.
- Tests:
  - `tests/test_lora_kernels.py` (CUDA with Triton, 14 tests). The kernel against ComfyUI's expression; plain
    LoRAs (alone and stacked; strengths 1, 0.7, −1, 2.5, 0; alpha none or numeric; bf16/fp16/fp32 factors on
    fp16/bf16/fp32 weights) against `comfy.lora.calculate_weight`, counting that every one took the kernel.
    Every case that must fall back: DoRA, a LoCon mid weight, offsets, `strength_model`, functions, diff and set
    patches, a failing matmul, a bf16 intermediate, non-contiguous and CPU weights. The tracing rule, and a kernel
    that fails after its probe.
  - `bench/scenarios/compile_.py`: a model with a LoRA, eager (the fused tail on CUDA) and under torch.compile.
- Not done, with the reasons:
  - Custom-op registration: with D9, nothing new runs inside a compiled graph before M6, which registers the
    kernels as custom ops when E4 starts.
  - Pinned or resident LoRA factors. Per 1024² step with the turbo LoRA, the factors' copies cost 17 ms and their
    fp32 conversion 54 ms. Resident fp32 factors would take 284 MiB of VRAM (viggle r256: 2.6 GiB), which moves
    memory decisions on 4 GB (R2). Pinning saves at most the 17 ms. Both become opt-ins in M11.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 254 passed, 1 expected failure | 5 min 47 s |
| `bench/compare.py` on CUDA: lora, compile (with the new LoRA case), layers | identical: 50, 18 and 124 tensors | 2 min |
| `bench/e2e.py`: 13 jobs in 3 configurations (LoRA, dynamic VRAM + LoRA, partial load + LoRA, TorchCompileModel) | identical, outputs and decisions | 2 min (0.1.3 cached) |
| torch.compile of the test model, eager warm-up first | the same graphs as 0.1.3: 3 graphs of 97, 4 and 40 nodes with a LoRA (84, 4 and 27 without), the same 9 graph breaks (`as_subclass` on `GGMLTensor`, already in 0.1.3) | — |
| LoRA tail alone, 16.8M elements (Anima's 2048×8192), bf16 | 1.83 → 0.73 ms | — |
| `layer` suite, 5 rounds against 0.1.3 | all 24 LoRA cases "better" (B/A 0.811–0.930: Q4_K 2048×8192 at 1024 tokens 6.98 → 5.92 ms, its LoRA overhead 2.42 → 1.36 ms); all 24 cases without a LoRA "same" (0.993–1.020) | 6 min |
| `e2e-quick`, 3 rounds against 0.1.3 | every latent identical in 6 of 6 runs. Turbo LoRA, steady s/step: 0.912 → 0.789 at 512² (−13.5%), 1.978 → 1.857 at 1024² (−6.1%); torch VRAM peak 1559 → 1464 and 1668 → 1573 MiB; job wall time 7.54 → 6.53 s and 17.17 → 16.58 s. Jobs without a LoRA: "same". One "worse": the first step of a server's first LoRA job, 3.05 → 3.29 s (the probe and Triton's start, once per session) | 15 min |

What could still be better:
- The rest of the LoRA cost is unchanged: the fp32 matmul (50 ms per 1024² turbo-LoRA step), the factors'
  conversion to fp32 (54 ms) and their copies to the GPU (17 ms, synchronous).
- torch.compile breaks 9 times on a GGUF model (`as_subclass` on `GGMLTensor`), in 0.1.3 too. Removing the breaks
  changes what inductor fuses, so it belongs to M6 with E4.
- Without Triton (Windows without triton-windows, macOS, the CPU) everything stays ComfyUI's math.
- The first LoRA forward per dtype in a session pays the probe and loading the kernel, 0.2–0.3 s (a slower first
  step in `e2e-quick`); the first one on a machine also Triton's compile, about 0.7 s (then its disk cache).

### M9 — exact compiled dequantization (done 2026-12-07)

What was built:
- `gguf_next/kernels/dequant_compat.py`, the compat tier from S4: 0.1.3's eager block functions compiled by inductor
  with `emulate_precision_casts`, one fused kernel per call, with the cast to the caller's dtype inside it.
  - A (device, type, compute dtype, output dtype) runs compiled only after its probe matched the eager kernel bit
    for bit: sane, random and special-value blocks at 64, 67 and 131 blocks. The probe's eager run also builds the
    device's lookup tables outside of tracing. A failing compile turns its type off; three such types turn the tier off.
  - CUDA only. On the CPU inductor's C++ backend isn't exact (Q4_K and Q5_K differ in every dtype, Q6_K in native
    and bf16) and Q8_0 gets slower, so the CPU keeps the eager kernels.
  - Not while torch.compile traces (D9), not with `compile_dequant` on (0.1.3's own compiled path, unchanged).
  - Each combination is a clone of a template function: its own code object, so its own dynamo cache (one entry,
    the block count dynamic). It calls a private copy of the block function and compiles with `fullgraph=True`.
  - Inductor options: `compile_threads=1` (the default pool of compile workers held about 5.7 GB in 13 processes)
    and `triton.autotune_pointwise=False`. Autotuning made fresh processes 2–4× apart: in the first `micro-cuda` run,
    `bench/results/micro-cuda-quiet-20261207-121626-m9.json`, IQ1_M took 0.27–1.17 ms between rounds. The fixed
    heuristic is as fast as its best pick and compiles faster.
- `dequant.dequantize(..., out_dtype=None)`: the final cast, fused on CUDA. `dequantize_tensor`, the embedding row
  gather and the dynamic VRAM layout pass their dtype. `dispatch.Gate` takes keys of any length.
- Tests (`tests/test_dequant.py`, CUDA): every quantized type through the tier against eager with three dtype
  combinations, bit for bit, with the gate open; the rules (tracing, `compile_dequant`, CPU, failing compiles); the
  tier next to `compile_dequant` in one session.
- `bench/run.py --suite micro-cuda`: the micro cases on CUDA only, 3 rounds.

Found by the test suite and fixed. In a session that had used `compile_dequant`, the tier ran `compile_dequant`'s
compiled code: Q4_1 was 1 ulp off in 129 of 2816 values, while its probe had passed earlier.
- The first wrappers were made with `exec`, and dynamo routes a function without a source file through one shared
  helper frame (`external_utils.wrap_inline`). All wrappers shared that frame's cache.
- When it hit the recompile limit, dynamo ran the wrapper's frame eagerly. The block function then ran as a frame
  of its own, where `compile_dequant`'s entry for the same code object matched.
- The fix is the clone, the private copy and `fullgraph=True` above. The regression test fails on the old
  construction and passes now.
- The kernel scenario of `bench/compare.py` now really compiles all ~325 combinations, 221 s in the comparator's
  empty cache; before the fix most combinations fell back to eager past the limit, which is why it took 6 s.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 257 passed, 1 expected failure | 11 min |
| `bench/compare.py` on CUDA, every scenario | identical: kernels 975 tensors (every type × 13 dtype combinations × 3 block sets), layers 124, lora 50, compile 18, compile_kernels 147, interop 8, state dicts, nodes | 7 min |
| `bench/e2e.py`, 13 jobs in 3 configurations | identical, outputs and decisions | 2 min |
| `micro-cuda`, 3 rounds against 0.1.3 | 75 cases "better", 1.3–29×; 3 "same" (BF16, not in the tier). Native → bf16: Q4_K 2.19 → 0.49 ms, Q5_K 3.15 → 0.58, Q6_K 3.08 → 1.20, Q8_0 0.99 → 0.42 (16M elements) | 6 min |
| `layer`, 5 rounds against 0.1.3 (with M8) | 41 "better", 7 "same" (medians 2–15% faster), none worse. Q4_K 2048×8192, 1024 tokens: 4.56 → 2.72 ms, with a LoRA 6.99 → 4.15 ms | 6 min |
| `e2e-quick`, 3 rounds against 0.1.3 (with M8) | every latent identical in 6 of 6 runs. Steady s/step: 512² 0.611 → 0.382 (−37.5%), 1024² 1.680 → 1.446 (−14%), 1024² cfg 4 3.084 → 2.848 (−7.7%), turbo LoRA 0.914 → 0.571 (512²) and 1.981 → 1.636 (1024²); torch VRAM peak same or lower. "worse": each server's first job, first step 1.81 → 5.73 s, wall 8.42 → 10.76 s (compiles in an empty inductor cache; with a filled cache Anima's three types take 2.2–2.4 s) | 15 min |

What could still be better:
- The CPU: an exact faster path needs the kernels' half-precision math rewritten with explicit fp32 steps and
  roundings that a compiler must keep, then checked against the eager kernels. Up to half of a CPU text-encoder
  prompt (S1: Gemma 4 12B, 47–54 s of ~105 s) is dequantization.
- Q6_K: inductor's kernel takes 1.2 ms on 16M elements, about 4× what the memory traffic needs; a hand-written
  kernel for it, under the same gate.
- Every session pays at its first steps: for Anima's three types 5.2 s with an empty inductor cache and 2.2–2.4 s
  with a filled one (tracing, cache loads, probes); at 512² that is about 10 steps' savings. Persistent dynamo
  artifacts, or compiling in the background while the first steps run eager, could take most of it away.
- The full test suite takes 11 min instead of 6, since the comparator compiles every combination.
- Exactness rests on inductor's `emulate_precision_casts`. The gate checks every combination at run time, and CI
  runs against torch releases.
- The precise tier for `compile_dequant` (E5) moves to M6 with D9.

### M5 — classic backend, surgical (done 2026-12-07)

What was built:
- Model saving and merging (`GGUFModelPatcher` in `nodes.py`; both failed in 0.1.3, M2):
  - `patch_weight_to_device` takes ComfyUI's `return_weight` / `force_cast`. With `return_weight=True`, ComfyUI's way
    of saving a model, a quantized weight goes through its layer's own `get_weight`: dequantized to the model's compute
    dtype (`manual_cast_dtype`, else `get_dtype()`, else a text encoder's single dtype, else float32), with the loader's
    `dequant_dtype` and the patches applied after dequantization, as in a forward pass. Unquantized weights get their
    patches as the patcher bakes them, or come as they are when baked already.
  - `model_state_dict_for_saving`: every GGML layer's weight and bias becomes ComfyUI's `LazyCastingParam` over a meta
    tensor of the saved dtype and logical shape. safetensors writes the header from it and asks for the data one
    tensor at a time. ComfyUI's own version wrapped raw blocks in a float parameter (0.1.3's RuntimeError) and kept
    the fake meta tensors of a fully loaded GGUF layer's state dict.
  - `model_state_dict` drops the VRAM estimate's fake `<layer>.temp.weight` entry (ModelMerge, hooks and
    `add_patches` read it).
  - `get_key_patches` gives quantized weights a convert function that dequantizes them. ComfyUI casts the raw blocks
    to its float intermediate dtype before converting; byte values survive that cast exactly (integers up to 255 in
    fp16, bf16 and fp32), so they are cast back and dequantized in that dtype.
- RAM (`gguf_next/classic/offload.py`, no ComfyUI imports):
  - Heap trim (`malloc_trim`, glibc) after every load and unload. Found by recording glibc's heap at the end of each
    prompt (`bench/perf_nodes`, mallinfo2): switching between Anima and Qwen-Image 2.1 left 2.5 GB of freed weight
    buffers inside the heaps (M9 code, `bench/results/switch-quiet-20261207-133512-m9-mallinfo.json`). Once one freed
    chunk has raised glibc's mmap threshold, every buffer up to 32 MB comes from the heaps. The trim returned 3.2 GB in
    0.2 s in a test, and takes under 1 ms when there is nothing to return.
  - The mmap release copies on the host (`module._apply(lambda t: t.to(offload_device, copy=True))`): the bytes and
    placement of 0.1.3's round trip through the GPU, without VRAM; a no-op where the round trip was one.
  - Restore on unload, for models the patcher kept memory-mapped. The loader registers every GGUF file mapping by
    address; before the model first goes to the GPU, the patcher records the parameters whose data lies in one
    (`FileBacking`, on the model, so clones share it). Unloading to the CPU re-points every recorded parameter that is
    off the CPU to its file data, and ComfyUI's `.to(cpu)` has nothing left to copy. `partially_unload` moves modules
    one at a time: for the duration of that call a module's own `.to(cpu)` re-points first. Keys with a live backup
    (patched or hooked unquantized weights) are left to ComfyUI's restore. The copy-to-RAM policy keeps its copies.
- Smaller:
  - `GGMLOps.Embedding`: a table of 64k+ rows, which always takes the file's tensor at load, starts as a zero-stride
    placeholder instead of an allocated table (Windows commits the memory: 2 GB for Gemma 4 12B's table). A table the
    file lacks is allocated at load, uninitialized, as 0.1.3 had it.
  - `ggml_aware_cast_bias_weight` passes every call on as made; 0.1.3 always added `offloadable`.
  - `pin_weight_to_device` never pins a GGMLTensor (explicit; ComfyUI's pin gate refused the class already).
  - The duplicate-install warning looks for a registration of the `UnetLoaderGGUF` node id in another pack's
    `nodes.py` or `__init__.py`; ComfyUI-MultiGPU defines a class of that name without registering it.
- Harness:
  - `INTENDED` in `bench/compare.py`: differences made on purpose, by tensor name or result path with the reason,
    reported and not failed. Only where 0.1.3 raised an error or under a documented exception: here saving and merging
    in `interop`.
  - A weight adapter that fails is a recorded event (`patch_failed`, from ComfyUI's "ERROR lora <key> <error>" log
    line) and part of the compared decisions; run.py prints the count per job.
  - `bench/micro.py --suite unload`: a model kept memory-mapped, loaded partly onto the GPU, unloaded, loaded and
    unloaded again, one process per side and round.
  - glibc heap statistics in every prompt record (`bench/perf_nodes`).
- Tests: `tests/test_classic.py` (13), the contract test for every new override, the comparator's intended
  differences and failed-patch events.

Tried and dropped, both bit-identical:

Read-ahead for models kept memory-mapped (S2's suggestion for LTX's slow second job). Every GGML layer whose weight
stayed on the CPU touched a handle on each call; it learned the order in which layers run and asked the kernel to
read the next 512 MiB of file-backed weights (`madvise(MADV_WILLNEED)` from a helper thread).
- The kernel reads at most one read-ahead window per call (`force_page_cache_ra` caps it at max(io_pages, ra_pages),
  4 MiB on this btrfs), so the first version, one call per tensor, read only each tensor's first 4 MiB: `mincore`
  showed 4 of 64 MiB resident after one call over 64 MiB, all 64 after calls in 2 MiB pieces.
- Mapping the pages as well (`MADV_POPULATE_READ`, so they count as in use) brought nothing.
- In 2 MiB pieces it read everything, and that hurt LTX-2.5 (14.7 GiB on 15 GiB of RAM): a server's first job ran at
  28–46 s/step against 0.1.3's 15.0–15.2 in the same session ("worse", 3 rounds), and 12.6 s/step in a run of the
  same code with read-ahead off. 512 MiB of pages read ahead tip a model that barely misses the page cache into
  thrashing. A cold Gemma 4 12B gained: first encode 19.4 → 15.3 s in a bare process (a second encode the same).
- Not worth its risk on this machine; M7's file streaming (aimdo) is the path for models larger than RAM.

Copying a quantized layer's weights on ComfyUI's offload stream, as ComfyUI's own layers do with
`--async-offload` (the NVIDIA default). Same bits, and Qwen-Image 2.1 at 512² went from 1.58 to 1.27 s/step, but on
4 GB it ran out of VRAM:
- The first version kept each raw copy alive with `record_stream`. With the CPU no longer blocked by the copies, they
  piled up: 3746 instead of 2914 MiB, and a dequantization ran out of memory.
- With ComfyUI's protocol (the offload stream waits for the compute stream after the dequantization, so freed copies
  are reused in stream order), memory stayed bounded in a test where the GPU is slower than the copies. In
  `e2e-qwen`, though, the viggle LoRA jobs ran out of VRAM in the LoRA's matmul on 60–112 layers per server
  (0.1.3: 8–12; M9's single run: 0). ComfyUI's LoRA code logs that error and leaves the layer without the LoRA, so
  the jobs "succeeded" with a different image. After such errors the server twice aborted in cudaMallocAsync's
  free (`CUDA error: invalid argument`).
- The runs are kept as `bench/results/switch-quiet-20261207-170651-m5-offload-stream.json` and
  `...-160232-m5-offload-stream-smoke.json`; the e2e-qwen run has no results file (the server died in its last job).
- It needs a VRAM budget that covers the copies in flight next to the LoRA's temporaries, and its own decision
  record; later, with M7's file streaming or M11's resident LoRA factors.

Found in 0.1.3: on this 4 GB GPU the viggle LoRA jobs of `e2e-qwen` lose the LoRA on 4–7 layers per job, in every
run, a different set each time (blocks 4–7 in one run, 5–7 in another, 4, 5 and 10–12 in a third). ComfyUI's
`LoRAAdapter.calculate_weight` catches the out-of-memory error of its matmul and returns the weight unpatched, with
one log line, and the job reports success. That is M3's "non-reproducible job after an out-of-memory error". With
M9's smaller dequantization temporaries it happened in 1 of 6 viggle jobs of M5's run (4 layers); the other five
are bit-identical across rounds. The harness now records each failed patch as a decision (`patch_failed`) and
prints the count per job.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 277 passed (0.1.3's expected failure is fixed) | 10 min |
| `bench/compare.py`, CPU and CUDA, every scenario | identical, plus the 25 intended differences of model saving and merging in `interop` | 8 min |
| `bench/e2e.py`, 13 jobs in 3 configurations | identical, outputs and decisions | 6 min |
| `unload`, 3 rounds against 0.1.3 | Qwen-Image 2.1 kept memory-mapped with 2.3 GB on the GPU: an unload left 2168 MiB of new anonymous RAM and took 824 ms, now 0.1 MiB and 67 ms; loading it again 500 → 417 ms; the first load the same. Two "worse" rows are 0.5 against 0.6 MiB | 2 min |
| `switch`, 3 rounds against 0.1.3 | every latent identical in 6 of 6 runs, memory decisions identical. Anonymous RAM after the Anima jobs that follow a switch: 0.1.3 4.0–5.6 GiB (it varies by session), now 2.87–2.90 GiB in every round; after the Qwen-Image jobs 5.6 → 4.7 GiB. Steady s/step (M9's kernels): Anima 0.62 → 0.39, Qwen-Image 2.1 at 512² 2.35 → 1.58; Qwen-Image's VRAM peak 3650 → 2914 MiB. The first Anima job: +70 MiB and a 4.4 s longer first step, M9's compiled kernels (as in M9's `e2e-quick`) | 20 min |
| `e2e-qwen`, 3 rounds against 0.1.3 | 0.1.3: the warm job runs out of VRAM in every run, so does the first viggle job, and the second viggle job loses the LoRA on 6–7 layers, a different set each run. Now every job runs; the warm and the second viggle job are bit-identical in 3 of 3 runs, the first viggle job lost the LoRA on 4 layers in 1 of 3 (see above). The cold job identical in 6 of 6: 6.01 → 5.22 s/step, VRAM peak 3610 → 2954 MiB (M9) | 22 min |
| `te`, `minimax` and `ltx`, 3 rounds each against 0.1.3, twice: with the first read-ahead (4 MiB per tensor) and with the read-ahead in 2 MiB pieces (both dropped; these suites' timings are therefore not the committed code's) | every conditioning and latent identical to 0.1.3 in all runs: Qwen3-VL-8B/32B and Qwen3.5-9B 6 of 6 per job; LTX-2.5 6 of 6 per job, bit for bit across fresh servers (open since M3); MiniMax H3 6 of 6. Gemma 4 12B on the GPU: 0.1.3 runs out of VRAM in every run; with M9's kernels it runs (with read-ahead: 50–54 s for load + encode, 11 s for a second encode). LTX-2.5's steps vary 2–4× between servers on both sides (first job 15–45 s/step, second 25–70 s/step): see read-ahead above. Anonymous RAM after encoding +0.3 GiB and after LTX/MiniMax jobs +80 MiB, the same in M9's single runs: its compiled-kernel machinery | 4 h |
| `ltx`, the committed code (read-ahead off), 1 round, this code only | first job 12.6 s/step, second job 53.4 s/step, its first step 15.4 s (0.1.3 in the same session: 15.0–15.2 and 24.6–70.1 s/step, first steps 17–19 s) | 9 min |
| Read-ahead on/off, Gemma 4 12B on the GPU in a bare process, the file dropped from the page cache first | first version: load + first encode 24.8 → 15.2 s, a second encode 11.5 → 11.6 s; in 2 MiB pieces: 19.4 → 15.3 s and 12.3 → 11.7 s. M9's single `te` run (second encode 82 s) was slow for another reason, not reproduced | 6 min |
| `e2e-quick`, 3 rounds against 0.1.3 (regression check) | every latent identical in 6 of 6 runs. Steady s/step as with M9 (512² 0.612 → 0.383, 1024² 1.688 → 1.450, turbo LoRA at 1024² 1.991 → 1.655). Anonymous RAM after the LoRA and cfg 4 jobs 3.9 → 2.8 GiB (M9: 4.06 GiB; the heap trim). First jobs +70 MiB (M9) | 15 min |

What M9 already fixed among M3's out-of-VRAM cases (single runs of M9's code,
`bench/results/*-m9-oomcheck.json`): Qwen-Image 2.1 at 1024² runs its warm second job (5.23 s/step, torch peak 2430
MiB) and the viggle jobs (6.85 s/step); Gemma 4 12B encodes on the 4 GB GPU (load + encode 104 s, a second encode
82 s, torch peak 2127 MiB).

What could still be better:
- Restore on unload covers models kept memory-mapped. A model copied to RAM copies its GPU part back on unload, as in
  0.1.3: that is what the copy policy is for.
- The trim makes free RAM visible again, so the automatic policy copies a model into RAM where it kept it
  memory-mapped before (switch suite: Qwen3-VL-8B, 7.9 GiB, after three switches). Same bits and GPU decisions;
  more RAM in use.
- LTX-2.5's second job in a session stays as in 0.1.3 (25–70 s/step, against the 8 GiB cgroup's 17 s/step): read-ahead
  was dropped (above), M7's file streaming is the next attempt. The committed code's `ltx`, `minimax` and `te`
  timings come from single runs or runs with read-ahead on; a 3-round run of the committed code is still to do.
- The heap trim is Linux-only (glibc); Windows has no glibc heap (untested).
- Copies of offloaded quantized weights still block the GPU's queue (tried and dropped above).
- LoRA extraction (LoraExtract) from a GGUF model still sees the meta placeholders of a GGUF layer's state dict.
  Hook LoRAs on quantized weights (E3) are M6.
- A LoRA that runs out of VRAM is silently dropped from its layer by ComfyUI itself. The pack could reserve the LoRA
  math's VRAM next to the dequantization reserve, but that moves memory decisions (R2): for M6 with the Legacy node.

### M6 — per-model options, exceptions E1, E2, E3 and E5, GGUF Legacy Processing (done 2026-12-08)

What was built:
- Per-model options (`gguf_next/options.py`). `GGUFModelPatcher.gguf_options` holds `dequant_dtype`, `patch_dtype`,
  `compile_dequant` and `legacy`; the loaders set it and every clone copies it. Each `load()` writes it into a slot the
  model's GGML layers share (`_gguf_slot` in each layer's `__dict__`: no module, parameter or buffer), and the layers
  read the slot on every call (`GGMLLayer.options_in_effect()`): Linear layers take the model's `dequant_dtype` and
  `patch_dtype` (only Linear layers read them in 0.1.3), every layer its `compile_dequant`. A layer without a slot
  (built from `GGMLOps` outside the GGUF loaders) or of a legacy model reads 0.1.3's class attributes and process-wide
  switch, which the loaders still set on every run.
  - No APPLY_MODEL wrapper, unlike §4.10. ComfyUI loads a clone anew whenever its patch identity (`patches_uuid`)
    differs from the one the shared model holds (`load_models_gpu` detaches the other clone, `partially_load`
    unpatches), and the only thing that changes options on a clone, GGUF Legacy Processing, gives it a new identity.
    Clones with the same identity share weights and options.
- E1, E2: the options above. E5: `compile_dequant=True` dequantizes with the regular kernels in float32 (unless
  `dequant_dtype` names another dtype) and rounds once to the compute dtype; on CUDA as one compiled kernel (M9's exact
  tier), on the CPU eagerly. Rounding the float32 result once gives the nearest representable value, so it is never
  further from float32 than 0.1.3's compiled path. Legacy models keep 0.1.3's inductor-compiled kernels.
- E3: hook (scheduled) LoRAs reach quantized weights. `patch_hook_weight_to_device` puts a hook's patches on the
  GGMLTensor's runtime patch list, where regular LoRAs go, so they are applied after dequantization on every call;
  `patch_cached_hook_weights` does the same for ComfyUI's MaxSpeed hook cache, and `unpatch_hooks` restores the list
  the model had. Unquantized weights and legacy models take ComfyUI's path, which on quantized weights logged an error
  and left the layer without the LoRA (0.1.3, M2).
- GGUF Legacy Processing (v0.1.3) (`nodes_extra.py`, category `bootleg`): optional MODEL and CLIP; each GGUF one
  becomes a clone with `legacy=True` and a patch identity of its own; anything else passes unchanged.
- Divergence warning: once per model and setting, when the model's own option differs from 0.1.3's process-wide value
  at that moment and the model has weights the option acts on (quantized Linear weights, patched ones, any quantized
  weight), and when its `compile_dequant` agrees with the switch but rounds otherwise (E5). Checked at every load and
  each time ComfyUI hands the model out (`LoadedModel.model_load` calls `model_patches_to` with `model_dtype()`;
  unloading calls it with a device, which is skipped), so a model that stayed loaded while another loader ran is caught
  too. E3 warns once per model when a hook LoRA first reaches a quantized weight. §4.2 said once per prompt;
  once per model gives the same information with less noise.
- Harness:
  - `options` scenario (both devices): the loaders in the orders where 0.1.3's options leak into another model;
    0.1.3's result, through the Legacy node on a side that has it, under the case's name (bit for bit), the 0.2
    default under `0.2/` (intended differences).
  - `interop`: hook LoRAs through the Legacy node (bit for bit), the default under `hooks_0.2` (intended).
  - `bench/e2e.py`: a `legacy` configuration (a LoRA job and a `compile_dequant` job, both through the node, bit for
    bit) and `INTENDED` for the default `compile_dequant` job: its outputs may differ, its status, output shapes and
    decisions may not.
- Tests: `tests/test_options.py` (10), the interface allowlist of the planned new nodes, contract tests for the four
  new overrides (`patch_hook_weight_to_device`, `patch_cached_hook_weights`, `unpatch_hooks`, `model_patches_to`), the
  e2e verdict of an intended difference.

E4 not taken (§9 D10). Under TorchCompileModel inductor traces 0.1.3's dequantization ops and fuses them itself, and
S4 measured that compile as fast as the exact tier (median ratio 1.02 over 100 type and dtype cases). Putting M9's
kernels into the traced graphs would change compiled output's last bits for no measured gain. Compiled graphs keep
0.1.3's ops: TorchCompileModel gives 0.1.3's bits (e2e `compile/anima_512_torch_compile`), and the Legacy node has
nothing to restore there. M8's 9 graph breaks per forward (`as_subclass` on GGMLTensor) stay; what removing them
would gain is not measured.

What the new defaults change (`options` scenario, CUDA; layers whose output differs from 0.1.3's):
- `e1_unet`, an Advanced loader with `dequant_dtype=target`, then a plain loader: 19 of 28 layers (one per type). In
  0.1.3 the model lost its setting to the later loader. The other 9: the unquantized BF16, F16 and F32 weights, and
  six types that give the same values either way.
- `e1_clip`, a GGUF text encoder, then an Advanced loader with `dequant_dtype=target`: 15 of 15. In 0.1.3 the encoder
  took the later loader's setting.
- `e2_plain`, a plain model loaded after an Advanced loader with `compile_dequant`: 9 of 28. 0.1.3 compiled its
  dequantization too.
- `e2_compiled`, the `compile_dequant` model itself: 17 of 28 (E5).
- End to end, `compile_dequant` on Anima: 63,948 of 65,536 latent values differ, by up to 2.29 after 4 steps; the
  memory decisions are identical.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 293 passed | 12 min |
| `bench/compare.py`, CPU and CUDA, every scenario (also run by the suite) | identical, plus the intended differences: 32 in `interop` (M5's saving and merging, the hook LoRAs under `hooks_0.2`) and 99 in `options` (the defaults under `0.2/`). Every result through the Legacy node is 0.1.3's, bit for bit | in the suite |
| `bench/e2e.py`, 15 jobs in 4 configurations, 0.1.3 run twice afresh | 14 identical, outputs and decisions, among them both jobs through the Legacy node (a LoRA, `compile_dequant`); the default `compile_dequant` job is the intended difference (E5) with identical decisions | 7 min |
| `layer`, 5 rounds against M5 (`089f669`): the options' overhead | all 48 cases "same"; median ratio 1.002 (with a LoRA 1.003, without 0.999). 14 intervals lie above 1, by at most 1.0%, under the 2% floor (`bench/results/layer-quiet-20261208-075909-m6-overhead.json`) | 6 min |

What could still be better:
- The dynamic VRAM path (`dynamic_vram` = on) keeps 0.1.3's process-wide options: M7.
- Large token embeddings are dequantized at load, before any model options exist: they follow the process-wide
  switch, as in 0.1.3.
- `compile_dequant` on the CPU now runs the regular kernels in float32 eagerly; 0.1.3 compiled them with inductor's
  C++ backend (not measured; few users).
- TorchCompileModel's graph breaks (above).
- The divergence warning names a setting, not the layers it changes; GGUF Inspect (M11) can list them.
- A LoRA whose math runs out of VRAM is still dropped from its layer by ComfyUI (M5). Reserving VRAM for it would move
  memory decisions (R2), so it needs an exception of its own, with the Legacy node keeping 0.1.3's reserve: not done
  here, to be decided.
- The README still describes 0.1.3 (`compile_dequant` as one switch, among others): M13 rewrites it; `docs/` has the
  0.2 behaviour.

### M7 — dynamic VRAM backend: GGUF weights read from the file (done 2026-12-08)

What was built:
- File slices (`gguf_next/dynamic/fileslice.py`). In dynamic VRAM mode ComfyUI moves a weight to the GPU each time it
  was evicted; a weight whose storage carries `_comfy_tensor_file_slice` is read from its file by comfy-aimdo, into
  a pinned buffer or straight to the GPU (`comfy.memory_management.read_tensor_file_slice_into`), any other weight is
  copied from memory. ComfyUI's safetensors loader marks every tensor; GGUF tensors are views of the reader's memory
  map and carried no mark, so 0.1.3 copied every weight through the map: page faults, and the page cache holding the
  model next to aimdo's pinned copies. The dynamic loader now marks every tensor that views the GGUF file unchanged
  (its whole storage, offset 0, the file range the mapping registry gives for its address), the quantized blocks of a
  QuantizedTensor included. Tensors the loader built anew keep the copy from memory. One file object per file,
  closed with the last of its slices. Only when ComfyUI has file slices (v0.18) and runs comfy-aimdo.
- The mapping registry of M5 moved to `gguf_next/mappings.py` and records each mapping's file and offset;
  `file_range(t)` gives the file bytes a tensor views.
- Per-model options: the dynamic path keeps 0.1.3's processing. Its quantized weights are ComfyUI QuantizedTensors
  whose layout dequantizes without seeing the model, and clones share them, so per-model or per-clone options (E1,
  E2, E5, the Legacy node) would need a model-aware dequantize. `compile_dequant` there stays the process-wide switch
  and `dequant_dtype` / `patch_dtype` stay ignored (with 0.1.3's warning): same bits as 0.1.3.
- Not done, not reachable from the six nodes without changing a default: text encoders on the dynamic path (the
  CLIP loaders have no switch; GGUF Backend Options, M11) and with them row-gathered quantized embeddings.
- Harness: `ltx-dyn` and `minimax-dyn` (the `ltx` / `minimax` runs through the Advanced loader with `dynamic_vram`
  on); every prompt record counts the weights comfy-aimdo read from their file, copied from its pinned buffers and
  copied from other memory (`bench/perf_nodes`). Tests: `tests/test_dynamic.py` (ComfyUI's own reader reads every
  marked tensor's bytes back from the file; copies and partial views stay unmarked), the file-slice contract.

Gate: the dynamic path does not become the default (§9 D11). It gives the classic path's bits wherever ComfyUI makes
the same batching decision, and ComfyUI makes a different one under VRAM pressure:
- `s3` (quiet) and `s3` in a 4 GiB memory cgroup: Anima 512² cfg 1, 1024² cfg 4 (cond and uncond batched on both
  paths) and 1024² with the turbo LoRA give identical latents and batch shapes on both paths. Every dynamic prompt
  read Anima's 529 GGUF weights (1320 MiB) from the file.
- `s3-vram`: Anima 1536² cfg 4, the classic path runs cond and uncond one at a time, the dynamic path batches them:
  588,378 of 589,824 latent values differ (max |Δ| 3.59), as in M3. Anima 2048² cfg 4 and Qwen-Image 2.1 partly
  loaded at 1024², cfg 1 and 2.5: identical, the same batches.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 299 passed | 12 min |
| `bench/e2e.py`, 15 jobs in 4 configurations (0.1.3 cached) | 14 identical, outputs and decisions, both dynamic VRAM jobs among them (Anima: 685 of 685 tensors read from the file); `compile_dequant` the intended E5 difference | 3 min |
| `s3` quiet, `s3` in a 4 GiB cgroup, `s3-vram` (one side, one round) | the gate above | 4 + 4 + 7 min |
| `ltx-dyn`, 3 rounds against 0.1.3 | LTX-2.5 Q4_K_M (14.6 GiB on 15 GiB of RAM): a server's first job 13.74 → 7.97 s/step (0.575, CI [0.518, 0.619]), its second 18.26 → 9.47 (0.507 [0.467, 0.544]); wall 130 → 81 s and 158 → 78 s; peak anonymous RAM 12.2 → 9.8 GiB; torch peak 616 → 424 MiB (M9). Per job 0.1.3 copied 36–43 GiB out of the memory map, M7 read 49–52 GiB from the file and nothing from the map. Disk reads the same in the first job (~51 GiB), 33 → 48 GiB in the second: comfy-aimdo drops what it read from the page cache. Every latent identical in 6 of 6 runs, and to the classic path's (M5's run). The classic path on these jobs: 12.6–15 and 25–70 s/step (M5, other sessions) | 29 min |
| `minimax-dyn`, 3 rounds against 0.1.3 | MiniMax H3 Q4_K (10.6 GiB): 8.03 → 5.58 s/step (0.697 [0.692, 0.704]) and 8.43 → 6.09 (0.731 [0.719, 0.752]); peak anonymous RAM 10.9 → 9.8 GiB; torch peak 774 → 324 MiB; nvidia-smi peak of the second job 3614 → 3700 MiB. The second job reads 11.4 GiB from disk instead of 0.6 (page cache, as above). Latents identical in 6 of 6 runs and to the classic path's. The classic path: 9.2–9.4 and 8.84–8.94 s/step (M3) | 17 min |

What could still be better:
- The batching difference above. The dynamic path could answer ComfyUI's free-memory question during sampling as
  the classic path would, or become the default as a documented exception with the Legacy node.
- Per-model options and the Legacy node on the dynamic path (above).
- Text encoders on the dynamic path, through GGUF Backend Options (M11).
- ComfyUI's fast-disk mode (`--fast-disk`, automatic on NVMe drives it recognizes; this laptop's btrfs reports none)
  reads file slices straight to the GPU without pinned buffers. It was not measured here.
- comfy-aimdo drops the pages it read from the page cache, so a model that would fit there is read from disk again in
  every job (MiniMax: 11.4 GiB per job instead of 0.6). Faster here even so; on a slow disk it can cost. ComfyUI's
  policy, not the pack's.

### M10 — architecture registry, MoE text encoders, vision towers (done 2026-12-08)

What was built:
- The architecture registry (`gguf_next/arch/`, data only):
  - `diffusion.py`: the fingerprints `tools/convert.py` writes the architecture string from and the loader detects it
    with, moved from `convert.py`, which imports them (it still runs as a script). `IMG_ARCH_LIST`.
  - `text.py`: one `TextArch` per llama.cpp text-encoder family, the loader's steps in order: tokenizers rebuilt from
    the metadata (each under a condition on the token table), when the token table is dequantized, tensors dropped,
    the key map, fix-ups by name, the vision tower (`mmproj` projector types, optional or not, placeholders without
    one, the `model.` prefix rule). `loader.apply_text_arch` runs a spec; the functions stay in `loader.py`, and
    every name 0.1.3 defined there is still importable from it. State dicts byte-identical (comparators).
- `GGMLOps.MoEExperts`, ComfyUI's `ops.MoEExperts` for GGUF banks `[E, out, in]`. GPT-OSS (Lens) and Ming-Image text
  encoders build their experts with it, which the GGUF layers lacked, so 0.1.3 couldn't build them at all.
  - The bank stays quantized where ComfyUI put it; an expert's blocks go to the GPU and are dequantized when its tokens
    run (a GPT-OSS 20B layer: 420 MB of MXFP4 blocks, one expert 4.4 MB).
  - `weight_odd`: a second bank whose rows go between the first's, llama.cpp's split of GPT-OSS's interleaved gate_up
    bank kept apart instead of copied into one (6.8 GB at load).
  - A patch on a bank (a LoRA on experts) is applied to the dequantized bank; the VRAM estimate counts one expert's
    dequantization; the bank's own parameters are exempt from the loaders' clean-up of stray quantized tensors
    (`ggml_params`), which dequantized the second bank to float16 at first (12 GiB more for GPT-OSS).
  - Bit for bit ComfyUI's own op on the same weights (tiny GPT-OSS and Ming-Image expert blocks).
- GPT-OSS from llama.cpp's GGUFs: the names of ComfyUI's Lens text encoder file (no `model.` prefix, no output head),
  the split gate/up biases interleaved back, and `tokenizer.json` rebuilt from the GGUF's vocab, merges and control
  tokens with the o200k pre-tokenizer (the same JSON as the one ComfyUI's file embeds).
- Vision towers: Qwen3.5's `mmproj` (`qwen3vl_merger`) already loaded through the Qwen3-VL mapping, now checked.
  Gemma 4's (`gemma4v`) is new: names from gguf-py's tensor map, clip bounds back to scalars, the patch embedding
  back to its linear layout. The same file's audio tower (`gemma4a`) is left out: mapped the same way, ComfyUI heard
  unintelligible audio in a speech clip llama.cpp understood from the same file, and the cause wasn't found.
- An `mmproj` alone in its folder must also match the encoder's width (`clip.vision.projection_dim`): a folder holding
  two sizes of one model handed the larger model's `mmproj` to the smaller one, which then failed to load (0.1.3 too).
  The projector type is also read from `clip.vision.projector_type` (files with vision and audio towers).
- GGUF text encoders loaded partly onto the GPU: ComfyUI's classic patcher loads modules largest first until its
  budget is spent and leaves the rest where they are; for modules without weight casting (GPT-OSS's attention sinks,
  Gemma 4's clip bounds and audio scales) that is the CPU, next to activations on the GPU. The CLIP loaders' patchers
  (`move_strays`) now move those modules' parameters and buffers as well; diffusion models keep the patcher's own
  placement. Unquantized GGUF tensors assigned to bare parameters become plain tensors in text encoders
  (`plain_unquantized`): GPT-OSS's conditioning came out as a GGMLTensor, whose `clone()` returns itself.
- Tests: `tests/test_arch.py`, `tests/test_moe.py`, the partial-load test in `tests/test_classic.py`.

Checks on real files (this laptop, RTX 3050 Laptop 4 GB):
- gpt-oss-20b MXFP4 (ggml-org) as Lens's text encoder, against ComfyUI's own Lens text encoder
  (`gpt_oss_20b_nvfp4.safetensors`), each in a real ComfyUI server: the same 435 tensor names and shapes, the same
  tokenizer (the rebuilt `tokenizer.json` parses to the same object), the same token counts and masks; conditionings
  within cosine 0.9966 and 0.9979 (per token median 0.999, minimum 0.955; two different prompts: 0.73). The GGUF keeps
  the published MXFP4 experts, ComfyUI's file re-quantized them to NVFP4. Load 2.5 s, about 8 s per prompt (all 11 GiB
  streamed from RAM: ComfyUI's planner puts nothing of it on a 4 GB GPU).
- Qwen3.5-9B Q4_K_M and gemma-4-E2B-it Q4_K_M with Unsloth's `mmproj`, asked through ComfyUI's tokenize/generate (as
  the TextGenerate node) what a drawn image shows: "The image features a red square and a blue circle." / "The image
  contains a red square and a blue circle."

Numbers:
| Run | Result | Time |
|---|---|---|
| Full suite, ComfyUI 0.46.4, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 310 passed | 13 min |
| `bench/compare.py`, CPU, `state_dicts` and `nodes` (29 synthetic files, every text-encoder family) | identical, after the registry and every later change | 1 min |
| `bench/compare.py --scenarios real_files --real all` (12 local GGUFs, 83 GB) | 10 identical. gemma-4-E2B-it: its 601 tensors identical, plus the 659 of its vision tower (its `mmproj` now loads); gpt-oss-20b: mapped to ComfyUI's names (0.1.3 left llama.cpp's names, which ComfyUI can't build a model from) | 18 min |
| `bench/e2e.py`, 15 jobs in 4 configurations (0.1.3 cached) | 14 identical, outputs and decisions; `compile_dequant` the intended E5 difference | 2 min |
| `load`, 3 rounds against M7 (`6cc24a3`) | every case "same", except gemma-4-E2B-it: 2.11 → 2.24 s cold, 1.89 → 2.19 s warm, the vision tower its `mmproj` now adds (`bench/results/load-quiet-20261208-155740-m10-registry.json`) | 4 min |

What could still be better:
- Gemma 4's audio tower (above).
- ComfyUI's planner reserves a large offload buffer for a MoE bank (it counts its raw bytes twice, as for a weight cast
  to float16) and puts none of GPT-OSS on a 4 GB GPU; telling it an expert's cost could keep some layers resident.
- Ming-Image loads only from GGUFs with ComfyUI tensor names; llama.cpp converts its LLM (Ling 2.0) but not ComfyUI's
  combined encoder. Not tested on a real file (none exists).
- No Lens image was generated: the Lens diffusion model wasn't downloaded. The conditioning check above stands in.
- The README still lists GPT-OSS as unsupported (M13). `lcpp.patch`'s arch lists and `convert.py`'s tensor rules from
  the registry: M12.

### M11 — GGUF Backend Options, GGUF Inspect (done 2026-12-08)

What was built:
- **GGUF Backend Options** (`nodes_extra.py`): three opt-ins, set on a clone with a patch identity of its own (like the
  Legacy node's), for a MODEL and a CLIP; new fields of `gguf_next/options.Options`. Off by default, and with
  everything off the clone computes bit for bit as its input. GGUF Legacy Processing wins (`legacy` makes every layer
  read 0.1.3's state). Models on dynamic VRAM pass through with a warning.
  - `precise_dequant`: `GGMLLayer.options_in_effect` gives every layer type float32 compute with one rounding
    (`compile_dequant`'s tier from M6, now for any GGUF model or text encoder, overriding the loader's `dequant_dtype` /
    `patch_dtype`), and a patched weight is dequantized and patched in float32 and rounded once by the caller's cast
    (`patches_in_float32`; not MoE banks, where it would double a whole bank's VRAM). The divergence warning stays
    quiet for it: the user chose it.
  - `lora_mode` bypass: `get_weight(..., bypass=list)` keeps a quantized Linear weight's patches out of the weight
    when all of them are plain LoRAs (`lora_kernels.side_terms`: a `LoRAAdapter` without DoRA, mid weight or reshape,
    `strength_model` 1, no function, numeric strength and alpha, an offset along either dim of the 2-D weight, factors
    that fit), and `Linear.forward` adds Σ strength·alpha/rank·up(down(x)): down(x) in the activations' dtype, then one
    `addmm_` per LoRA into the output or its slice, the scale and the sum in cuBLAS's float32 epilogue. All or none per
    weight, since other patches don't commute with a LoRA kept outside (DoRA normalizes the weight, GLoRA reads it, a
    set patch replaces it). Conv, Embedding and MoE layers stay exact; saving a model still bakes the LoRAs in.
  - `lora_vram_reserve`: an `OUTER_SAMPLE` wrapper on the clone puts `memory.lora_reserve_bytes` into
    `memory_required` while that model samples: the largest patched quantized weight times its dequantized copy (2
    bytes per element, 4 with `precise_dequant`) plus its largest patch's temporaries, measured on CUDA per kind
    (`memory.LORA_PEAK_BYTES`: plain LoRA through the fused tail 4.1, DoRA 8.0, LoHa 18.0, diff 4.0; ComfyUI's
    expression for a LoRA 10), less the loader's dequantization reserve; weights on the side path
    and hook LoRAs are handled. `memory_required`'s wrapper now reads both reserves (the same value when there is no
    LoRA reserve, so decisions are unchanged: `bench/e2e.py`).
- **GGUF Inspect**: a STRING report (also logged, and as `ui.text` for API clients): files, types with counts and
  sizes, the differences from 0.1.3 (E1, E2, E3, E5, Backend Options, Legacy), dequantization precision and kernel tier
  per type from the gates' state, LoRA counts (per call, side path), placement, mmap, reserves. An output node that runs
  on every prompt (`IS_CHANGED` NaN), so nothing downstream of a model is re-executed because of it.
- Bench: `layer-options` (process suite, `bench/micro.py`), the `options`, `options-ref` and `options-ref-precise`
  server suites, and `bench/quality.py` (decodes saved latents with the suite's VAE, PSNR per pair).
- Tests: `tests/test_backend.py` (14 cases); the contract test covers the wrapper API, `current_loaded_models` and
  `loaded_size`. Also passes against ComfyUI v0.3.68.

Numbers (RTX 3050 Laptop 4 GB; Anima Q4_K_M, its turbo LoRA (rank 32, 508 patches, no offsets), 8 steps):
| Run | Result | Time |
|---|---|---|
| `layer-options`, 1 run (2048×2048, 2048×8192, 8192×2048; Q4_K, Q8_0; rank-32 LoRA) | the LoRA's cost per call, exact → bypass: 1024 tokens −60…−78%; 4096 tokens −27…−32% on the MLP shapes, 2048×2048 +8% / ±0. Error against float32 math per call: the same for both (bf16's rounding of the output dominates; see the turbo LoRA row). `precise_dequant`: about the same speed per layer, error 2.68 → 2.64 × 10⁻³ (Q4_K) | 15 s |
| `options`, 2 rounds, one side | turbo LoRA 512²: 0.578 → 0.475 s/step with bypass (no LoRA 0.386); 1024²: 1.640 → 1.603 (no LoRA 1.466). Torch peak 1464 → 1435 / 1573 → 1540 MiB. `precise_dequant`: 0.386 → 0.405 s/step at 512², 1.466 → 1.483 at 1024². `lora_vram_reserve`: reserves nothing for Anima (the dequantization reserve, 181 MB for a 32.9M-element Q4_K weight, covers the 101 MB of the largest patched weight): latents bit for bit exact's. Every job identical in both rounds | 9 min |
| `bench/quality.py` on that run | exact vs bypass: PSNR 17.4 dB (512²), 17.3 dB (1024²); regular vs precise: 34.3 dB, 21.2 dB; with vs without the LoRA: 11.3 dB. The images (decoded and looked at): bypass gives exact's picture (same character, outfit, pose, composition) with other strands and edges; precise the regular picture with smaller changes | 1 min |
| `options-ref`, 1 round, each image against the same generation in float32 compute (`model_dtype` float32, 3.8–5.1× slower) | with the LoRA: exact 16.5 dB, bypass 21.1 dB at 512²; exact 15.3, bypass 17.9 dB at 1024² (latents 0.33 / 0.17 and 0.49 / 0.35 relative). Without: regular 32.5, precise 33.9 dB at 512²; 22.2, 21.2 dB at 1024² | 8 min |
| The turbo LoRA on the real weights (448 patched quantized Linear layers) | it changes a weight by 0.36–0.45% of its norm, at bf16's resolution. The exact path (dequantize to bf16, add the LoRA, round) applies 71% of that change in the median layer (p10 51%, p90 90%) and leaves 24–31% of the changed elements as they were: a systematic loss, the same in 0.1.3 and city96. Per call with random inputs it doesn't show: bf16's rounding of the output, 1.6× the LoRA's effect, hides it (median error 1.61 exact, 1.62 bypass) | 1 min |
| `options-ref-precise`, 1 round (9.99 GiB available, gate lowered to 9.9) | `precise_dequant` with the turbo LoRA (patched in float32, rounded once) against float32 compute: 23.3 dB at 512², 23.5 dB at 1024² (latents 0.16 / 0.18), exact 16.5 / 15.3 dB. Cost: 0.564 → 0.669 s/step at 512², 1.640 → 1.754 at 1024² | 5 min |
| LoRA peak VRAM per patch kind (CUDA, a 3072×12288 Q4_K and Q8_0 weight, bf16 output) | bytes per weight element beyond the dequantized copy: plain LoRA through the fused tail 4.1, ComfyUI's expression with `patch_dtype` bf16 4.0, DoRA 8.0, LoHa 18.0, diff 4.0. Dequantization alone 0.08–0.12, now that the compiled kernels run (`DEQUANT_PEAK_BYTES` has the eager kernels' 4 and 5.5) | 1 min |
| Full suite, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 330 passed; then `tests/test_backend.py` with the CUDA Inspect test and the measured reserve constants, 15 passed | 12 min |
| `bench/e2e.py`, 15 jobs in 4 configurations (0.1.3 cached) | 14 identical, outputs and decisions; `compile_dequant` the intended E5 difference. The reworked `memory_required` wrapper leaves every decision as it was | 3 min |

What could still be better:
- The default LoRA path loses part of a LoRA below bf16's resolution (the 71% above), in 0.1.3 and city96 alike; the
  six nodes keep it, bit for bit. `precise_dequant` fixes it for every patch type at 7–19% per step, bypass for plain
  LoRAs at a gain. Worth stating in the README (M13).
- The side path costs time per token: the LoRA's cost per call falls by 60–78% at 1024 tokens but not at all on
  2048×2048 layers at 4096 tokens, and video has 10–100× more tokens. A per-call choice by a cost model (tokens ×
  (in + 2·out) against in · out · 12 bytes) would always take the cheaper path; not done, since the bits would then
  depend on the batch size.
- The side path adds one pass over the output (`addmm_`). Dequantizing into a weight buffer with up's columns appended,
  and appending down(x) to x, would fold it into the layer's own GEMM.
- `precise_dequant` costs 1–5% per step on Anima without a LoRA and 7–19% with the turbo LoRA: the float32 versions
  of the K-quant kernels are 21–32% slower than the native ones (16M elements: Q4_K 0.49 → 0.59 ms, Q5_K 0.59 → 0.73,
  Q6_K 1.20 → 1.58; Q8_0 0.42 either way), and patched weights are patched in float32. A kernel that computes in
  float32 only where the native one rounds could close most of the first gap.
- Not built: a fused dequant-GEMM (the compiled kernels made dequantization 1.3–29× faster and the step is GPU-bound;
  a fused kernel would mainly save the dequantized weight's VRAM, 2 bytes per element of one layer), and a cache of
  patched weights (Anima's turbo LoRA patches 2.04 G elements, 3.8 GiB in bf16: more than the GPU, and copying it from
  RAM every step costs more than recomputing).
- The dequantization reserve (`DEQUANT_PEAK_BYTES`, measured with the eager kernels) keeps 4–5.5 bytes per element of
  the largest weight free where the compiled kernels need 2.1: on CUDA about 3.4 bytes per element too much (Anima: 106
  of 173 MiB). Shrinking it would load more of a large model on the GPU, but changes memory decisions and so the bits
  (R2): an opt-in memory policy for Backend Options.
- Backend Options on the dynamic VRAM path (ComfyUI's own LoRA path there), and for Conv layers.
- Inspect can't show its report on the node without a frontend extension; Preview Any shows it.

### M12 — tools: generated llama.cpp patch, streaming converter (done 2026-12-08)

What was built:
- The llama.cpp side of the registry, `gguf_next/arch/lcpp.py`: the 30 architectures `tools/lcpp.patch` teaches
  llama-quantize, in the patch's order, with their C++ names (`ernie` is `LLM_ARCH_ERNIE_IMAGE`) and the tensors each
  keeps in the source precision (`Rules(keep, exact)`, or a list the patch shares: `keep_flux`, `keep_generic`).
- `tools/lcpp_patch.py` writes `tools/lcpp.patch` from `tools/lcpp.patch.in`, the patch with seven placeholders (the
  enum, the name map, the cases of the image and RoPE switches, the generic switch, the two shared lists, the
  per-architecture rules), and recomputes every hunk header. `--check` compares. It always writes LF, which git apply
  needs; `.gitattributes` keeps both files LF on Windows checkouts.
- `tools/convert.py` streams: the source is read lazily (safetensors' `safe_open`, in the order `load_file` gives: the
  file's data order with safetensors 0.8, names before; a zip checkpoint memory-mapped; an old pickle loaded whole, as
  before), every tensor is planned from its dtype and shape with 0.1.3's rules, the header, metadata and tensor list are
  written first, then each tensor is converted and written. A bf16 tensor written as BF16 is copied, with gguf-py's
  quieting of signaling NaNs, instead of going through float32 and back. The output goes to `<dst>.part` first.
- Tensors with more than 4 dims (the Conv3d patch embedding of Wan and HunyuanVideo): written in F32 with the trailing
  dims merged and the shape under `comfy.gguf.orig_shape.<name>`, which the loaders (city96's too) restore. Before, they
  were left out of the file, saved to a fix file in the working directory and put back with `fix_5d_tensors.py`.
- `tools/fix_5d_tensors.py`, still needed for files converted before 0.2, and `tools/read_tensors.py` read with the
  pack's reader. The old fix tool failed on every file with NumPy 2.5 (`int()` of a one-element array); the new one
  writes the tensors the way the converter now does.
- Tests: `tests/test_tools.py` (13); the converter and fix tool of M11 kept in `tests/reference/` as the reference.
  Bench: `bench/convert_bench.py`.

Numbers (this laptop):
| Run | Result | Time |
|---|---|---|
| `tools/lcpp_patch.py --check` | the generated patch is byte for byte the committed one; llama.cpp `v1.1.0` (a local clone) with it: applies, llama-quantize builds | 1 min 41 s build, 6 jobs |
| `bench/convert_bench.py`, waiANIMA 4.18 GB bf16, 685 tensors, cold page cache (`bench/results/convert-quiet-20261208-222817-m12.json`) | new 7.5–7.6 s against M11's 21.0 s; peak anonymous memory 366–394 against 4443 MiB, mapped file pages 2.7–2.9 against 4.0 GB; the outputs byte for byte the same. An earlier run: 8.1–8.5 against 24.7 s | 1 min |
| That output through the built llama-quantize, Q4_K_M | 16 s, 0.3 GB of RAM; every tensor's type that of the published `anima-turbo-v1.1-Q4_K_M.gguf` (685 tensors: 386 Q4_K, 124 Q6_K, 169 F32, 6 BF16) | 16 s |
| A synthetic Wan model with a 5-D tensor through llama-quantize Q4_K_M | new converter → quantize loads exactly as old converter → quantize → old `fix_5d_tensors.py`: all 7 tensors, the patch embedding 5-D F32; llama-quantize keeps the 4-D tensor and copies the shape metadata | — |
| `tests/test_tools.py` | 13 passed with ComfyUI, 12 and 1 skipped without | 11 s |
| Full suite, `GGUF_TEST_DEVICE=cuda GGUF_TEST_COMPILE=1` | 344 passed | 12 min |

What could still be better:
- Only the lists of the patch come from the registry; its C++ code (the type rules, the 3-dim fixes for SD3, AuraFlow
  and Wan, the IQ refusal) stays hand-written in the template.
- The patch's `index` lines keep the committed blob hashes, so they go stale when the lists change: git apply doesn't
  read them, `git apply --3way` would.
- The converter wasn't run on a model larger than RAM (no such safetensors file here); it holds one tensor at a time.
- The tools were not run on Windows.

### M13 — docs and release (done 2026-12-08)

What was done:
- `docs/en/architecture.md` and `docs/architecture.md`: the compatibility policy (the frozen six nodes, the Python API
  other packs use, 0.1.3's results bit for bit and the four exceptions with GGUF Legacy Processing, what changes
  results only on request, the supported versions of ComfyUI, gguf-py, Python, GPUs and OSes), the layout, the path
  from file to state dict, computing with a quantized weight, per-model options, the tools, and the measured summary.
- `README.md` and `README.ru.md` rewritten for 0.2:
  - what's new, with the measured numbers against 0.1.3, and why the images stay 0.1.3's;
  - the comparison with city96 updated;
  - November's benchmark kept, labelled as v0.1.0's;
  - usage with the three new nodes and the 0.2 meaning of `compile_dequant`, `dynamic_vram`, LoRAs and saving;
  - known problems (fixed in 0.2, still open), limitations, tests, the 0.2 credits.
- `CHANGELOG.md`: a 0.2.0 summary above the milestone details. `pyproject.toml`: version 0.2.0.
- Review:
  - every relative link and `#anchor` in the Markdown files checked by a script; two links to the renamed benchmark
    heading fixed, none broken now;
  - `quants.md`'s speed table labelled as 0.1.x's;
  - `THIRD_PARTY_NOTICES.md` names GPT-OSS's pre-tokenizer pattern and Gemma 4's vision tensor names (M10, from
    llama.cpp and gguf-py) and the generated patch (M12);
  - every number in the README and the architecture page taken from a run recorded above.

Numbers:
| Run | Result | Time |
|---|---|---|
| Link check (README.md, README.ru.md, CHANGELOG.md, PLAN.md, `tools/README.md`, `docs/`, `docs/en/`) | 0 broken links or anchors | — |
| `tests/test_interface.py`, `test_interface_rules.py`, `test_facades.py`, `test_tools.py`, `test_arch.py` after the version bump | 119 passed | 30 s |

Left to Zrn59 (outward-facing, not done here): pushing `next-0.2`, merging it into `main`, the tag and the GitHub
release, which publishes to the Comfy Registry (`.github/workflows/publish.yml`).

What could still be better:
- §5 asked for a pre-release tag (0.2.0aN) per milestone; none were made, the commits are the record.
- The comparison with other packs is still November's, of v0.1.0; it wasn't re-run on 0.2.
- Every number comes from one laptop (RTX 3050 Laptop 4 GB, 15 GB RAM, Linux); Windows has only the CI job.
- `PLAN.md` and `tools/README.md` are in English only.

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
| E4 New kernels under `torch.compile` (TorchCompileModel). **Not taken (D10)**: compiled graphs keep 0.1.3's ops | TorchCompileModel on GGUF models (last bits) | Reference ops while tracing |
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

Order since M3 (D9): M4, **M8, M9**, M5, M6, M7, M10–M13. S1 put dequantization at 58% of a 512² step on a saturated
GPU and S4 found an exact route, so the kernels move ahead of the memory work. Until M6 ships the Legacy node, a
graph traced by `torch.compile` keeps 0.1.3's reference ops (no E4, no E5), so M8 and M9 stay bit-identical in eager
and compiled mode; their compiled-mode speedups switch on in M6 together with the node that undoes them. (Since M6, D10: they don't; inductor's own fusion of 0.1.3's ops is as fast.) M8's
Legacy-node criterion becomes "compiled output bitwise equal to 0.1.3's" until then.

---

## 6. Benchmark protocol (this laptop)
- Machine states (D4): **Quiet** (other apps closed, ≥10 GB available, comparable to the Nov-2026 benchmark) is primary; **Constrained** scenarios via cgroup `memory.max` on the ComfyUI process; the current state is recorded every run. Before quiet-state suites I ask you to close apps.
- ABBA order over ≥3 rounds, fresh server per group, cold runs via `posix_fadvise(DONTNEED)` (works without root here), first step reported separately, warm medians, bootstrap 95% CI of the new/old ratio.
- Thresholds: a claim needs a CI excluding 1 and an effect that reaches both the floor and the round-to-round spread of
  either side; regression gate: CI upper bound ≤ 1 + max(floor, spread). Floors (measured in M3, 0.1.3 against itself):
  1% for 1024² and video, 2% for 512², CUDA micro and layer cases and memory, 5% for CPU micro cases, 10% for disk reads.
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
~/ai_venv/bin/python bench/run.py --comfy ~/AI/ComfyUI --suite micro                   # 0.1.3 vs this checkout, ~8 min
~/ai_venv/bin/python bench/run.py --comfy ~/AI/ComfyUI --suite e2e-quick --rounds 3     # ~15 min, asked
PYTHON=~/ai_venv/bin/python bash bench/m3_baselines.sh ~/AI/ComfyUI [suite ...]          # every server suite, ~4 h, asked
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
| D9 | Kernels first: M8 and M9 run right after M4, before M5; compiled graphs keep the reference ops until M6 | After M3 (2026-12-07) |
| D10 | E4 not taken: compiled graphs keep 0.1.3's ops, so TorchCompileModel output stays 0.1.3's. Inductor already fuses them as fast as the exact tier (S4, median ratio 1.02) | M6 (2026-12-08) |
| D11 | The classic path stays the default of the six nodes; the dynamic VRAM path stays opt-in (`dynamic_vram` = on). Under VRAM pressure ComfyUI batches cond and uncond on it where the classic path does not, which changes the whole image (S3, M7) | M7 (2026-12-08) |
| D12 | GGUF Backend Options = three explicit opt-ins, off by default: precise dequantization (with float32 patching), the LoRA side path, the LoRA VRAM reserve. No automatic LoRA mode (the bits would depend on the batch size); a fused dequant-GEMM and a patched-weight cache not built (M11) | M11 (2026-12-08) |
| D13 | The tools keep gguf-py's writer (gguf stays for tools, §4.9); the converter's bytes stay 0.1.3's except tensors with more than 4 dims, now written as 4 with their shape in the metadata (no fix step); only the patch's lists are generated, its C++ code stays hand-written | M12 (2026-12-08) |
