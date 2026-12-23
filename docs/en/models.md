# Models

**English** · [Русский](../models.md)

## Diffusion models

GGUF-Next does not check `general.architecture` against a whitelist. If your ComfyUI version supports a model, its GGUF loads: ComfyUI detects the model from the tensor names. An unknown arch string gives a warning in the log, not an error.

Examples: Flux 1/2/3, Chroma, SD3.x, AuraFlow, HiDream / HiDream-O1, Cosmos / Anima, LTX-Video / LTX-2.x (AV), HunyuanVideo 1/1.5, Wan 2.x, Lumina 2 / Z-Image, Qwen-Image 1/2.1, Kandinsky 5, MiniMax H3, Krea 2, Ideogram 4, Omnigen2, Mochi, PixArt, HunyuanDiT.

GGUFs without metadata (stable-diffusion.cpp and other converters) are first matched against the key fingerprints in `tools/convert.py`. If no fingerprint matches, ComfyUI's detection decides.

Checked on real files:

| File | What was checked |
| --- | --- |
| Anima turbo Q4_K_M | full generation, bit-identical to upstream, LoRA, TorchCompileModel, run through a ComfyUI server |
| LTX-2.5 Distilled Q4_K_M | detected as `LTXAV`, full text-to-video generation with the Gemma 4 GGUF encoder |
| MiniMax H3 Q4_K (no metadata, sd.cpp) | detected as `MiniMaxH3`, full text-to-video generation with the Qwen3-VL-32B GGUF encoder. city96 and Nif00 fail with "unknown architecture" |

## Text encoders

| GGUF arch | Used by | Notes |
| --- | --- | --- |
| `t5`, `t5encoder` | Flux, SD3, Wan (UMT5) | UMT5 tokenizer rebuilt from metadata |
| `llama` | HiDream (Llama 3.1), Flux 2 (Mistral Small 3.x) | Q/K un-permute uses the head counts from the metadata |
| `mistral3` | Ernie-Image (Ministral 3 3B) | tekken tokenizer rebuilt |
| `qwen2`, `qwen2vl` | Qwen-Image, HunyuanVideo 1.5, Kandinsky 5, Omnigen2, LongCat | + `mmproj` |
| `qwen3` | Z-Image, Flux 2 klein, ACE-Step 1.5, Anima | |
| `qwen3vl` | Krea 2, FLUX.3, Qwen-Image 2.1, JoyImage, Boogu, MiniMax H3 (32B) | + `mmproj`. The 32B is detected as 32B, not as 8B |
| `gemma2` | Lumina 2 | norm `−1` fix, sentencepiece tokenizer |
| `gemma3` | NewBie, LTX-2 | |
| `qwen35` | MOSS-Image | Gated DeltaNet fix-ups; optional `mmproj` for image inputs |
| `gemma4` | Gemma 4 E2B, E4B, 31B in llama.cpp layout | tokenizer rebuilt; optional `mmproj` for image inputs (0.2; its audio tower isn't loaded) |
| `gpt-oss` | Lens (gpt-oss-20b) | 0.2. The MoE experts stay quantized as published (MXFP4); tokenizer rebuilt from the file |
| any, with **ComfyUI tensor names** | Gemma 4 for LTX-2.5, quantized CLIP-L/G and T5, Ming-Image (its experts as 3-D tensors, 0.2) | loaded as-is |

Checked on real files:

| File | What was checked |
| --- | --- |
| Qwen2.5-VL-7B Q4_K_M + mmproj | prompt encoding is bit-identical to upstream |
| Qwen3-VL-32B UD-Q2_K_XL + mmproj (MiniMax H3) | 902 tensors, no missing or unexpected keys, encoding, MiniMax H3 generation. city96, leejet, Nif00, molbal and ChrisColeTech fail on this file |
| Gemma 4 12B Q5_K_M (LTX-2.5) | 682 tensors, no missing keys, encoding, LTX-2.5 generation. city96, leejet, Nif00 and ChrisColeTech fail on this file; molbal gives the same encoding |
| gpt-oss-20b MXFP4 (ggml-org), as Lens's text encoder | the same 435 tensor names and shapes and the same tokenizer as ComfyUI's own Lens encoder file; conditionings within cosine 0.997–0.998 of that file's, whose experts are re-quantized to NVFP4; loads in 2.5 s, about 8 s per prompt on a 4 GB GPU |
| Qwen3.5-9B Q4_K_M + mmproj, gemma-4-E2B-it Q4_K_M + mmproj (Unsloth) | asked through ComfyUI's text generation what a test image shows, both name its red square and blue circle |

On a 4 GB card the Gemma 4 12B encoder for LTX-2.5 runs only on the CPU, with `--novram` (about 4 minutes per prompt on a laptop CPU). The limit is ComfyUI's encoder code, not the GGUF pack: it pads the prompt to 1024 tokens, keeps the output of all 49 layers and concatenates them. With no weights on the GPU at all that still needs more than 3.7 GB, and `--reserve-vram` does not help. Qwen3-VL-32B for MiniMax H3 runs on the GPU of the same card in the automatic mode, with a 2.8 GB peak.

### mmproj

Qwen2.5-VL and Qwen3-VL need an `mmproj-*.gguf` file in the same folder as the encoder; Qwen3.5 and Gemma 4 take one for image inputs.

- The loader compares file names without the quant suffix: `Model.Q4_K_M.gguf` finds `Model.mmproj-f16.gguf`.
- If no name matches and the folder holds exactly one `mmproj`, it is used only if its projector type fits the encoder and, since 0.2, its width too: in a folder with two sizes of one model, 0.1.3 handed the larger model's `mmproj` to the smaller one, which then failed to load.
- Gemma 4's `mmproj` also holds an audio tower. It isn't loaded: mapped the same way, it gave unintelligible audio in ComfyUI, while llama.cpp understood the same file.
- Without an `mmproj` the encoder still loads and prompts without an image work; Qwen2.5-VL logs an error, Qwen3-VL, Qwen3.5 and Gemma 4 a warning. An image input then stops the workflow with `MissingMmprojError`, which names the encoder file, the folder the `mmproj` goes in and the projector type it needs. Before 0.2 the encoder ran its vision tower on weights that were never loaded: Qwen-Image-Edit finished with no error and a wrong conditioning (city96's pack stops with `mat1 and mat2 shapes cannot be multiplied`). After adding the file, load the encoder again: free the model cache or restart ComfyUI.

## GGUF files

- Split models (`name-00001-of-00003.gguf`, written by llama.cpp's `gguf-split`): pick the first part in the loader. The other parts must sit next to it under their original names. Picking another part gives an error that names the first one.
- The pack reads GGUF files with its own reader. A text encoder's header, with its 150k–260k tokenizer strings, takes 40–110 ms to read instead of 7–18 s with gguf-py's reader. 0.1.3 also read it twice for encoders whose tokenizer is rebuilt from the file.
- The pack knows the tensor types itself. A file with a type the installed gguf-py doesn't know (MXFP4, NVFP4 or Q1_0 with gguf-py 0.13) loads anyway.
- Big-endian files, GGUF version 1 and damaged files are refused with an error that says why. Tensors with more than 4 dimensions (some older Wan and HunyuanVideo conversions) load. Since 0.2, `tools/convert.py` writes such tensors as 4 dimensions with their shape in the metadata, which loads the same; see [tools/README.md](../../tools/README.md).

## Saving, merging and memory (0.2)

- **Saving.** ModelSave, CheckpointSave and CLIPSave work with GGUF models; in 0.1.3 they failed. Each GGUF weight is saved as the model computes with it: dequantized to the model's compute dtype (bf16 or fp16 for most diffusion models), with its LoRA applied. The result is an ordinary safetensors checkpoint, not a GGUF file. Unquantized weights keep their dtype.
- **Merging.** ModelMergeSimple, ModelAdd, ModelSubtract and the CLIP merge nodes work with a GGUF model as the second model: it hands over its weights dequantized. In 0.1.3 they failed. With a GGUF model as the first model, the merge is applied after dequantization on every step, like a LoRA.
- **RAM over a session.** Loading and unloading models frees thousands of weight-sized buffers, which glibc used to keep inside the process. They now go back to the system after every load and unload (Linux). Switching between Anima and Qwen-Image 2.1, four times each (`switch` suite, 3 rounds): after every Anima job but the first the process holds 2.9 GiB of RAM; with 0.1.3, 4.0–5.6 GiB. Because free RAM is now measured right, the automatic `mmap_policy` copies a model into RAM a little more often than before.
- **Models kept memory-mapped** (bigger than free RAM, or `mmap_policy` = `keep mmap`): unloading no longer copies the weights that were on the GPU into RAM; they point back to the file. Qwen-Image 2.1 Q4_K_M with 2.3 GB on the GPU: an unload used to add 2.1 GiB of RAM and take 0.82 s; now it adds nothing and takes 0.07 s.
- **Loading.** The first load of a model copied into RAM copies its offloaded layers on the CPU, with no round trip through the GPU.
- Images and memory decisions are the same as 0.1.3's, bit for bit, in all of the above.

## Per-model options and GGUF Legacy Processing (0.2)

- The Advanced loader's `dequant_dtype`, `patch_dtype` and `compile_dequant` belong to the model it loads. In 0.1.3 they were global: the last loader that ran set them for every GGUF model and text encoder in the session, so one Advanced loader could change the image of another model, or of a GGUF text encoder, in the same workflow.
- `compile_dequant` gives that model's dequantization in float32 math with one rounding at the end, compiled into one kernel on NVIDIA GPUs. In 0.1.3 it was inductor's own rounding.
- Hook (scheduled) LoRAs, from the hook LoRA nodes, now reach quantized weights. 0.1.3 skipped them silently: ComfyUI logged an error and the layer ran without the LoRA.
- **GGUF Legacy Processing (v0.1.3)** (`bootleg` category) takes a MODEL and/or a CLIP. GGUF models and text encoders passed through it compute exactly as with 0.1.3, bit for bit: the last loader's settings apply, `compile_dequant` is 0.1.3's compiled path, hook LoRAs skip quantized weights. Other models pass through unchanged. Use it to reproduce an image made with 0.1.3.
- When a model computes differently from 0.1.3 because of the points above, the console says so once, with the setting and this node's name.
- TorchCompileModel gives 0.1.3's results unchanged; nothing to restore there.
- The dynamic VRAM path (`dynamic_vram` = on) keeps 0.1.3's behaviour: `compile_dequant` there is still one switch for the whole session. The large token embeddings dequantized while a text encoder loads also follow that switch.

## GGUF Backend Options and GGUF Inspect (0.2)

**GGUF Backend Options** (`bootleg` category) takes a MODEL and/or a CLIP from the GGUF loaders and sets how they compute; every setting changes the results a little. On its defaults the model computes exactly as without the node. Models from other loaders pass through unchanged, and so do GGUF models on the dynamic VRAM path (with a warning). A model that also passes through GGUF Legacy Processing computes as 0.1.3, whatever this node says.

LoRAs on GGUF models, by default (as in 0.1.3 and city96's pack): a weight is dequantized to bf16 and the LoRA is added to it, rounding to bf16 again. A turbo LoRA changes each weight by less than bf16 can resolve (Anima's: about 0.4% of the weight), so that rounding drops part of it: in the median Anima layer only 71% of the LoRA's change arrives (51–90% across layers), and a quarter of the elements it changes stay as they were. `precise_dequant` and `lora_mode` bypass both keep all of it. Against the same generation computed in float32 (`model_dtype` float32), Anima Q4_K_M with its turbo LoRA, 8 steps:

| | 512² | 1024² |
| --- | --- | --- |
| default | PSNR 16.5 dB | 15.3 dB |
| `lora_mode` bypass | 21.1 dB | 17.9 dB |
| `precise_dequant` | 23.3 dB | 23.5 dB |

The images keep the composition, character and outfit and differ in small details (strands of hair, edges); PSNR is that low because of such small shifts. Without a LoRA, `precise_dequant` changes little (33.9 against 32.5 dB at 512²).

- `precise_dequant`: every layer dequantizes in float32 and rounds once to the compute dtype, and a weight with LoRAs (or other patches) gets them in float32 before that one rounding, whatever the Advanced loader's `patch_dtype` says. What `compile_dequant` does, extended to patched weights, for any GGUF model or text encoder and every layer type (MoE experts take their patches as before: a whole bank in float32 would need twice the VRAM).
  - It costs time. The float32 versions of the K-quant kernels are 21–32% slower (Q8_0 the same), and patched weights are patched in float32. Anima Q4_K_M without a LoRA: 0.386 → 0.405 s/step at 512², 1.466 → 1.483 at 1024²; with the turbo LoRA 0.564 → 0.669 and 1.640 → 1.754 s/step. A patched layer needs 2 more bytes of VRAM per weight element while it runs. The first step compiles the float32 kernels.
- `lora_mode`: `exact` (the default) adds the LoRAs to the dequantized weight on every call, as before. `bypass` runs plain LoRAs on quantized Linear layers next to the layer instead: the layer's output plus strength × alpha/rank × up(down(x)). That skips building the LoRA's float32 product, as large as the weight, on every call.
  - LoRAs on a slice of a fused weight (q, k and v of one projection) work. A weight that also carries another kind of patch (DoRA, LoHa, LoKr, a diff) takes all of them into the weight, as with `exact`. Conv layers, embeddings and MoE experts always stay exact.
  - The side path costs time per token, the exact path per weight, so bypass pays off with few tokens. At Anima's layer shapes it removes 60–78% of a rank-32 LoRA's cost per call with 1024 tokens (a 512² image); with 4096 tokens (1024²) 27–32% on the MLP layers and nothing on the 2048×2048 ones. With many more tokens (video) it would cost more than it saves.
  - Anima Q4_K_M with its turbo LoRA, 8 steps on an RTX 3050 Laptop: 0.578 → 0.475 s/step at 512² (the LoRA's cost 0.192 → 0.089 s), 1.640 → 1.603 s/step at 1024² (0.174 → 0.137 s). Torch's peak VRAM 30 MiB lower.
  - Together with `precise_dequant`: a weight whose patches are all plain LoRAs takes them on the side path, any other patched weight takes its patches in float32.
- `lora_vram_reserve`: while the model samples, ComfyUI keeps VRAM free for the LoRA math of its largest patched quantized weight: its dequantized copy plus the patch's temporaries, measured per kind: 6 bytes per weight element for a plain LoRA, 12 for other LoRAs (DoRA), 20 for LoHa and the other kinds, 2 more with `precise_dequant`; less what the loader already keeps free for dequantization. Without it, on a nearly full card ComfyUI can run out of memory in that product; it logs the error and runs the layer without the LoRA, which changes the image while the job reports success. The reserve can put less of the model on the GPU and batch fewer conds. Weights whose LoRAs take the bypass path need none. For Anima Q4_K_M with its turbo LoRA the loader's reserve already covers it (181 MB for its largest weight against 101 MB), so nothing changes: the image is bit for bit the same.
- `compute` (after 0.2.1, diffusion models) picks between INT8 and float math. The GGUF loaders use `auto` on their own, without this node.
  - `auto`: INT8 where it is faster than float math on your machine, float everywhere else. A GPU is timed on its first use (a layer of a usual size both ways, about 0.1 s per quant type, counted with the unpacking) and has to be 1.15 times as fast in INT8; the console says what it measured. The candidates are NVIDIA RTX 20xx and newer, AMD RX 7000 and newer on ROCm, Macs with torch 2.16 or newer, and CPUs with AVX-512 VNNI or AMX. `precise_dequant`, and the Advanced loader's `dequant_dtype` or `patch_dtype`, ask for float math and get it. `int8`: also together with those, also where it isn't faster, and a warning where the hardware can't. `float`: bf16 / fp16, the images of 0.2, bit for bit, slower.
  - INT8 multiplies the model's large Linear layers in INT8 instead of bf16. The weights stay packed in VRAM; on each call one kernel unpacks a layer straight to INT8, rotated (ComfyUI's ConvRot) and with one scale per row, and comfy_kitchen's `int8_linear` quantizes the activations on the fly.
  - Speed on an RTX 3050 Laptop (4 GB): Anima Q4_K_M 1.44 → 0.87 s/step at 1024² and 0.41 → 0.22 at 512²; Qwen-Image 2.1 Q4_K_M at 1024², partly offloaded, 5.23 → 2.68, with the viggle LoRA r256 6.9 → 3.3. MiniMax H3, read from disk on every step, gains little on a short clip: 9.6–11.3 → 8.2–8.9. Taken alone, in VRAM, layers of LTX-2.5 and MiniMax H3 run 2.5–3.1× faster; whole LTX-2.5 generations weren't compared, on this machine the disk decides their speed.
  - Results change. One prediction of Anima against float32 compute of the same file is 1.8–13% off, where bf16 is 1.3–9% off and another quant of the model 7–34%. With `model_dtype` float16 in the Advanced loader int8 is about as close as plain bf16. Whole images, five Anima prompts at 768², 20 steps, against `precise_dequant`: PSNR 15.4–34.1 dB in float (25.8 on average), 15.7–32.7 in INT8 (24.6). So INT8 moves an image about as far from exact math as bf16 and fp16 rounding already does: the composition stays, details differ. With few steps more can change; in an 8-step test the subject took another pose.
  - Every quant type works. Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 and Q2_K to Q6_K are unpacked straight to INT8, faster than to bf16; molbal's Q8_CR and Q4_CR weights are multiplied as the file stores them; the others (IQ, TQ, FP4) go through fp16.
  - Plain LoRAs run beside the layer, as with `lora_mode` bypass. Layers with other patches, weights kept in BF16, layers (other than Q8_CR and Q4_CR) whose width isn't a multiple of 256, calls with fewer than 64 tokens, and models under TorchCompileModel compute in float. Text encoders and `dynamic_vram` models always do.
  - `int8_max_error` (percent, 3 by default) is the check on your model: at its first call every layer is compared with its float output on the real activations, and a layer that is further off keeps computing in float. The first prompt after loading decides, so a layer right at the limit could fall on either side of it; the models below stay well under. After the first generation the console says how many layers run in INT8 and how far off they are, and GGUF Inspect repeats it. For Anima Q4_K_M: 280 of 280 layers, 0.8% in the median, 1.6% at most; Qwen-Image 2.1 193 of 193 (0.9%, 1.9%), MiniMax H3 200 of 200 (1.2%, 2.1%). A lower limit gives closer images and fewer fast layers.
  - On the CPU oneDNN multiplies, with whatever INT8 instructions it finds (AVX-512 VNNI, AVX-VNNI, AMX). It is used only if it proves at least 1.3× as fast as float32 on that machine and gives right products: CPUs without VNNI or AMX (AVX2, early AVX-512) saturate and are refused. The INT8 weights are kept in RAM, one more byte per value, while a quarter of the RAM stays free (with `compute` = `int8`: 2 GiB); the remaining layers compute in float. On a Core i5-11400H (AVX-512 VNNI) Anima Q4_K_M at 512² takes 6.2 instead of 11.1 s/step; the first step takes about twice as long, it prepares the weights, so INT8 pays off from about the fourth step. AMX and AVX-VNNI weren't tried.
  - On AMD GPUs comfy_kitchen's own ROCm kernels multiply, on the matrix cores of RDNA3 and RDNA4 (RX 7000 and 9000). By AMD's figures INT8 has twice the throughput of fp16 on RX 9000 and the same on RX 7000, so `auto` may well stay in float on the latter. RX 6000 and older have no matrix cores and stay in float. Nobody has run it on an AMD GPU yet: the unpacking kernels compile for those chips, and like every kernel here they are checked on the device before first use. comfy_kitchen's code for AMD, up to its compiled kernels, is tested with stand-ins for those.
    - RX 9000 needs comfy-kitchen 0.2.44 or newer (ComfyUI 0.49), or 0.2.41 and older: in 0.2.42 and 0.2.43 the INT8 product is now and then wrong on these cards ([#380](https://github.com/Comfy-Org/comfy-kitchen/pull/380), [#399](https://github.com/Comfy-Org/comfy-kitchen/pull/399)), and the pack computes in float with them.
    - If ROCm sees a second GPU without matrix cores, usually the one inside the processor, comfy_kitchen turns INT8 off on all of them. Start ComfyUI with `--cuda-device` and the number of your card; the pack says so in the console.
    - On RX 9000 fp32 matrix products can close ComfyUI without a message ([hipBLASLt#2302](https://github.com/ROCm/hipBLASLt/issues/2302), ROCm 7.13 and 7.14). The pack's INT8 and its ConvRot unpacking make none there; a LoRA merged into the weight, and ComfyUI itself, may.
  - On Macs torch multiplies (`torch._int_mm`, on MPS since torch 2.16) and Metal kernels of this pack do the rest. GPUs before the M5 have no fast INT8 product: on an M4 the multiplication is nearly all of a layer's time (121 ms, against 4–6 for unpacking the weight), so `auto` is expected to stay in float there. The M5's neural accelerators are what this is for, on macOS 26.2 or newer; it hasn't been tried on one. The kernels are tested on a virtual M1 in CI, within 2% of exact math, and by compiling their source for the CPU.
  - Without Triton, as on most Windows machines, the weight goes through fp16 and comfy_kitchen's quantizer. The same if Triton is there but its kernels don't build. That is slower than Triton's kernels and still faster than float. With Triton hidden, on the RTX 3050: Anima 1024² at cfg 4.5 3.07 → 1.9 s/step (1.53 with Triton), Qwen-Image 2.1 5.7 → 3.3 (2.4).
  - On an NVIDIA or AMD GPU it needs a ComfyUI whose comfy_kitchen has `int8_linear`. Every kernel is checked on the device before its first use; if something is missing or fails, the model computes in float.
- The CLIP input takes `precise_dequant` and `lora_mode`; text encoding doesn't sample, so there is no reserve.

**GGUF Inspect** (`bootleg` category) takes a MODEL and/or a CLIP and returns a text report, also written to the log: the files; the weights by type with their sizes; how the model's results differ from 0.1.3's and why (exceptions E1–E5, Backend Options, Legacy Processing); how it dequantizes and which kernel runs per type (on NVIDIA GPUs the compiled kernel once it passed its check, or the regular one); its LoRAs (how many weights, how many take their patches on every call, how many take the side path); how much of it sits on the GPU, whether its weights are memory-mapped or copied to RAM, and the VRAM reserves. It runs on every prompt and shows the state at that moment. Connect its output to a Preview Any node to read it in the UI.

## Dynamic VRAM (0.2)

- With `dynamic_vram` on (Unet Loader (GGUF/Advanced)), ComfyUI's dynamic VRAM loader (comfy-aimdo) moves the weights between disk, RAM and VRAM itself. Since 0.2 it reads each GGUF weight straight from the file, into its pinned RAM buffers or directly to the GPU, as it does for safetensors files. 0.1.3 copied every weight out of the file's memory map, so the page cache held the model a second time next to those buffers.
- This pays off on models about as large as RAM. On an RTX 3050 Laptop (4 GB) with 15 GB of RAM, 3 rounds against 0.1.3:
  - LTX-2.5 Q4_K_M (14.6 GiB): 13.7 → 8.0 s/step for a session's first job, 18.3 → 9.5 s/step for the second, with 12.2 → 9.8 GiB of RAM at the peak. The classic path took 12.6–15 and 25–70 s/step on the same jobs.
  - MiniMax H3 Q4_K (10.6 GiB): 8.0 → 5.6 and 8.4 → 6.1 s/step, with 10.9 → 9.8 GiB of RAM. The classic path: 8.8–9.4 s/step.
  - The videos are not always bit for bit the classic path's: on a 4 GB GPU the LTX-2.5 latent with `dynamic_vram` differs from it (relative L2 difference 0.39). This is one reason the option is off by default.
- comfy-aimdo drops what it read from the page cache, so each job reads the model from disk again (MiniMax: 11.4 GiB per job instead of 0.6). On a fast disk that is cheap.
- Images are the same as on the classic path whenever ComfyUI batches the same way. Under VRAM pressure it can run cond and uncond together on the dynamic path where the classic path runs them one after the other (Anima at 1536², cfg 4, on 4 GB), and then the whole image changes. That is why the classic path stays the default.
- Reading from the file needs ComfyUI v0.18 or newer; older versions copy from the memory map, as 0.1.3 did. Options on this path work as in 0.1.3 (above).

## Limitations

- Ming-Image's text encoder has no llama.cpp GGUF; it loads from GGUFs with ComfyUI tensor names. Before 0.2, neither it nor GPT-OSS loaded from any GGUF: ComfyUI builds their experts with `ops.MoEExperts`, which the GGUF layers lacked.
- A file with llama.cpp names and an unknown arch does not load: the loader raises an error instead of returning a model with scrambled weights.
- Large token embeddings (64k rows or more) are dequantized to fp16 on load, as in upstream. This happens a few thousand rows at a time, so it needs about as much RAM as the fp16 table itself (the Gemma 4 12B of LTX-2.5: 2.0 GB instead of 6.9 GB). Tied-embedding generation goes through ComfyUI's cast path, which can't read quantized data.
