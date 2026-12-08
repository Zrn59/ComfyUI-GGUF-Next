# Quant types and speed

**English** · [Русский](../quants.md)

## Types

Every kernel that gguf-py has a numpy reference for is checked bit for bit against it, with fp32 output, on synthetic data (`tests/test_dequant.py`). With `gguf` 0.19 that is 24 types. Q1_0, Q2_0 and F8_E4M3 have a reference only in master gguf-py. Q8_K has none, so it has its own test, and so does Q1_0.

| Family | Types |
| --- | --- |
| Float / int | F32, F16, BF16, F64, I8, I16, I32, I64, F8_E4M3¹ |
| Legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q1_0², Q2_0¹ |
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K |
| I-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| Ternary | TQ1_0, TQ2_0 |
| Microscaling FP4 | MXFP4², NVFP4² |

¹ needs gguf-py from llama.cpp master, not on PyPI yet. ² 0.1.3 needed `gguf>=0.19`; 0.2 reads them with any gguf-py, since the type table is part of the pack.

With an older gguf-py the types marked ¹ are missing: such a file can't be read, everything else works. That is 35 types with master gguf-py and 33 otherwise.

Integer tensors (I8–I64) are never dequantized or cast to float. Quantized 1D tensors (norms, scalars from sd.cpp) are dequantized on load.

## Dequant speed in 0.1.x

Measured with 0.1.x, before the compiled kernels of the next section, which the regular path uses since 0.2. RTX 3050 Laptop, 4 GB, torch 2.11. One 3072×12288 weight (a Flux FFN layer) to fp16, median:

| Type | upstream | Next | Next + `compile_dequant` |
| --- | --- | --- | --- |
| Q8_0 | 1.5 ms | 1.5 ms | 0.9 ms |
| Q4_K | 4.5 ms | 4.5 ms | 0.8 ms |
| Q5_K | 6.3 ms | 6.3 ms | 0.9 ms |
| Q6_K | 6.3 ms | 6.3 ms | 2.8 ms |
| IQ4_XS | 6.9 ms | 6.9 ms | 0.7 ms |
| IQ3_S | 857 ms (numpy) | 10.3 ms | 1.5 ms |
| IQ2_XS | 638 ms (numpy) | 21.7 ms | 0.6 ms |
| IQ3_XXS | 735 ms (numpy) | 11.6 ms | 1.0 ms |

A full Anima 2B Q4_K_M step at a 64×64 latent (20 steps, averaged): 724 ms in upstream, 639 ms in Next. Peak VRAM for the whole run is 2.2 GiB in both, and the output is bit-identical.

The step gain comes from removing synchronous host→device copies inside dequantization. In a whole model, attention takes most of the time, so `compile_dequant` matters mostly for IQ and K quants and for small latents.

## Compiled kernels on NVIDIA GPUs (0.2)

On CUDA (and ROCm) the dequantization kernels run compiled by inductor with `emulate_precision_casts`, which keeps every rounding of the regular kernels. The values are the same, bit for bit. Each weight takes one fused kernel instead of 5–20, and the cast to the compute dtype happens inside it.

RTX 3050 Laptop, 16M elements in native precision cast to bf16 (the default path of a bf16 model), median of 3 runs against 0.1.3 (`bench/run.py --suite micro-cuda`):

| Type | regular kernels | compiled |
| --- | --- | --- |
| Q4_K | 2.19 ms | 0.49 ms |
| Q5_K | 3.15 ms | 0.58 ms |
| Q6_K | 3.08 ms | 1.20 ms |
| Q8_0 | 0.99 ms | 0.42 ms |
| IQ4_XS | 3.39 ms | 0.59 ms |
| IQ2_XS | 10.01 ms | 0.46 ms |
| IQ1_S | 6.91 ms | 0.42 ms |
| TQ1_0 | 4.63 ms | 0.81 ms |
| MXFP4 | 3.52 ms | 0.43 ms |

All 25 quantized types are 1.3–29× faster; BF16 stays as it was.

- Before a type's compiled kernel first runs on a GPU, it is checked against the regular kernel on sane, random and special-value blocks. If anything differs, or the kernel can't be compiled (no working Triton), the regular kernel runs, with one warning.
- The first steps of a session compile the kernels for the model's types, 0.4–3 s each. Later sessions start from inductor's disk cache. They compile in ComfyUI's own process: inductor's default pool of compile workers would hold several GB of RAM.
- On the CPU the regular kernels stay: inductor's C++ code rounds half-precision intermediates differently.
- With TorchCompileModel the whole model is compiled from the regular kernels, as before: the results are 0.1.3's, bit for bit. `compile_dequant` is below.

## compile_dequant

An option on Unet Loader (GGUF/Advanced). Since 0.2 it applies to the model that loader loads; in 0.1.3 it was one switch for the whole process.

- The model's weights are dequantized in float32 and rounded once to the model's dtype: at most half a unit in the last place from the float32 result, the closest an fp16 or bf16 value can be. On NVIDIA GPUs that is one compiled kernel per weight (the kernels above, checked the same way, compiled in the first steps); on the CPU the regular kernels run in float32.
- With `dequant_dtype` set, the kernels compute in that dtype, which gives the same values as without `compile_dequant`.
- Images differ from those of 0.1.3's `compile_dequant` in small details. GGUF Legacy Processing (v0.1.3) brings 0.1.3's behaviour back. It works together with the TorchCompileModel node.
- GGUF Backend Options' `precise_dequant` does the same for any GGUF model or text encoder, also with `dequant_dtype` set ([models](models.md#gguf-backend-options-and-gguf-inspect-02)).

### In 0.1.3, and through GGUF Legacy Processing

The dequant kernels are compiled with `torch.compile`, for every GGUF model in the process.

- Needs a working `triton` (a C++ compiler on CPU).
- The first steps are slower while it compiles. On Anima the first run took about 15 seconds extra.
- fp32 output is bit-identical to the regular path for every type.
- fp16/bf16 values are rounded differently. Inductor keeps intermediates in fp32, so the compiled path is closer to fp32. On every one of the 510 quantized tensors of Anima Q4_K_M it is at least as close as the regular path:

| Type | output | regular path, max rel. error vs fp32 | compiled |
| --- | --- | --- | --- |
| Q4_K | fp16 | 2.2e-3 | 6.9e-4 |
| Q6_K | fp16 | 8.7e-4 | 5.0e-4 |
| Q4_K | bf16 | 2.7e-2 | 7.2e-3 |
| Q6_K | bf16 | 7.9e-3 | 5.2e-3 |

- On a few-step model such small differences change details of the image. ComfyUI's own TorchCompileModel does the same to city96/ComfyUI-GGUF. So an image made with `compile_dequant` is not bit-identical to upstream:

<p align="center">
  <img src="../screenshot-compile.png" alt="compile_dequant and TorchCompileModel compared with no compile" width="720"><br>
  Anima turbo, 6 steps. Top: city96 with TorchCompileModel. Bottom: GGUF-Next with compile_dequant. PSNR against no compile: 29.0 dB and 27.0 dB.
</p>
- A type that fails to compile quietly falls back to the regular path for good.
- It is one switch for the whole process. It works together with the TorchCompileModel node.
