## Converting initial model

To convert your initial safetensors/ckpt model to FP16/BF16 GGUF, run the following command:

```
python convert.py --src E:\models\unet\flux1-dev.safetensors
```
Make sure `gguf>=0.13.0` is installed for this step (and `safetensors`, which ComfyUI already needs). Optionally, specify the output gguf file with the `--dst` arg.

The converter reads, converts and writes one tensor at a time, so it needs little RAM whatever the model's size: a 4.2 GB bf16 model converts in 7.5 s with 0.4 GB of memory, where the converter before 0.2 took 21 s and 4.4 GB, plus 4 GB of mapped file. The output is byte for byte the same (`bench/convert_bench.py`). It writes to `<dst>.part` first and renames it when done, so a failed conversion leaves no broken file.

If the architecture isn't recognized, you can force an arch string with `--arch <name>` (e.g. `--arch my_dit`). ComfyUI detects the actual model from the tensor names when loading, so the string is mostly informational.

> [!NOTE]  
> Do not use the diffusers UNET format for flux, it won't work, use the default/reference checkpoint key format. This is due to q/k/v being merged into one qkv key.
> You can convert it by loading it in ComfyUI and saving it using the built-in "ModelSave" node.

Tensors with more than 4 dimensions (the 3D patch embedding of Wan and HunyuanVideo) are written in F32 as 4 dimensions, with their shape in the file's metadata (`comfy.gguf.orig_shape.<name>`). llama-quantize keeps them as they are and copies the metadata, and ComfyUI-GGUF loaders restore the shape, so the quantized file works as it is. Before ComfyUI-GGUF-Next 0.2 these tensors were left out of the file and needed `fix_5d_tensors.py` after quantization (below).

## Quantizing using custom llama.cpp

A git clone of this repository gets the patch with Unix (LF) line endings whatever your git settings (`.gitattributes`). For a copy from elsewhere you may need to run the following script first in order to make sure the patch file is valid. It will convert Windows (CRLF) line endings to Unix (LF) ones.

```
python fix_lines_ending.py
```

Git clone llama.cpp into the current folder:

```
git clone https://github.com/ggml-org/llama.cpp
```

Check out the release the patch is made for, then apply the custom patch needed to add image model support to the repo you just cloned.

```
cd llama.cpp
git checkout tags/v1.1.0
git apply ../lcpp.patch
```

The patch targets llama.cpp `v1.1.0` (since ComfyUI-GGUF-Next 0.1.3; before that it was `b3962`). It may not apply to other versions. With 0.2's patch it applies and builds (checked on Linux, 1 min 41 s for llama-quantize with 6 jobs).

Compile the llama-quantize binary. A CPU build is enough, quantization does not use the GPU.

```
cmake -B build
cmake --build build --config Release -j --target llama-quantize
cd ..
```

The binary ends up in `llama.cpp/build/bin/` (`llama.cpp\build\bin\Release\` with Visual Studio). Only the Linux build was tested.

### Supported architectures

The patch (updated in ComfyUI-GGUF-Next) knows these arch strings:

- with model-specific rules: `flux`, `sd1`, `sdxl`, `sd3`, `aura`, `ltxv` (including LTX-2 audio/video), `hyvid`, `wan`, `hidream`, `cosmos`, `lumina2`
- with a shared rule set that keeps embedders, I/O projections and modulation tables in high precision: `flux2`, `flux3`, `chroma`, `hidream_o1`, `qwen_image`, `qwen_image21`, `minimax`, `ideogram4`, `krea2`, `mochi`, `pixart`, `hydit`, `kandinsky5`, `boogu`, `omnigen2`, `moss_image`, `ace`, `ernie` and the catch-all `comfy_dit`

`convert.py` writes these names automatically. For a model it doesn't recognize, use `--arch comfy_dit`.

The lists in the patch are generated (since ComfyUI-GGUF-Next 0.2): `lcpp_patch.py` writes `lcpp.patch` from `lcpp.patch.in` and the architecture table in `gguf_next/arch/lcpp.py`, which holds each arch's C++ name and the tensors it keeps in source precision. To add an architecture, add its fingerprint to `gguf_next/arch/diffusion.py` (so `convert.py` writes it) and a row to that table, then run `python lcpp_patch.py`; the tests check that the patch is up to date and knows every architecture `convert.py` writes.

### Quantize your model

Now you can use the newly built binary to quantize your model to the desired format:
```
llama.cpp/build/bin/llama-quantize E:\models\unet\flux1-dev-BF16.gguf E:\models\unet\flux1-dev-Q4_K_S.gguf Q4_K_S
```

Add `--dry-run` to print the type each tensor would get without writing a file.

The patch picks the type of each tensor for image models:

- embedders, input/output projections, modulation tables and similar tensors listed per arch stay in the source precision, and so do all tensors that are not 2D;
- the second FFN / MLP layer (`ffn_down`, `.mlp.layer2`, `.ff.net.2`, ...) gets more bits: Q4_0 → Q4_1, Q5_0 → Q5_1, Q3_K_M → Q4_K, Q3_K_L and Q4_K_S → Q5_K, Q4_K_M and Q5_K_M → Q6_K;
- so do the attention `v` weights: Q2_K → Q3_K, Q3_K_M → Q5_K for the first two and Q4_K for the rest, Q3_K_L → Q5_K, Q4_K_S → Q5_K for the first four, Q4_K_M and Q5_K_M → Q6_K;
- and fused `qkv` weights: Q3_K_M and Q3_K_L → Q4_K, Q4_K_M → Q5_K, Q5_K_M → Q6_K;
- a k-quant tensor whose row length is not a multiple of 256 is kept in F16;
- IQ file types (IQ1_S … IQ4_XS) are refused. An IQ type for chosen tensors through `--tensor-type` is allowed.

#### Per-tensor overrides

llama.cpp's own `--tensor-type` and `--tensor-type-file` options work with image models and take precedence over the patch's rules. `--tensor-type PATTERN=TYPE` sets the type of every tensor whose name contains a match of the regular expression `PATTERN`; the first matching pattern wins, and the option can be given several times. For example, to keep the Anima / Cosmos MLP down projection at Q4_0 instead of the Q4_1 upgrade:

```
llama.cpp/build/bin/llama-quantize --tensor-type "mlp\.layer2=q4_0" anima-BF16.gguf anima-Q4_0.gguf Q4_0
```

`--tensor-type-file FILE` reads the same `PATTERN=TYPE` entries from a file, separated by spaces or new lines. Patterns are lower-cased before matching. Overrides apply only to tensors the patch quantizes: they cannot quantize the tensors kept in source precision. `--pure` turns the patch's per-tensor rules off, so every quantized tensor gets the file type (row-size fallbacks still apply).

To change the C++ side, edit the patched llama.cpp, take the difference with `git diff` from the `llama.cpp` folder, and carry it into `lcpp.patch.in` (the generated lists stay placeholders there), then run `python lcpp_patch.py`.

### Files converted before 0.2 (5D tensors)

For HunyuanVideo / Wan 2.1 files converted with an older `convert.py`, the tensors with more than 4 dimensions were saved to `fix_5d_tensors_[arch].safetensors` in the folder the converter ran in. Put them back after quantization:

```
python fix_5d_tensors.py --src E:\models\video\raw\wan2.1-t2v-1.3b-Q8_0.gguf --dst E:\models\video\wan2.1-t2v-1.3b-Q8_0.gguf
```

Add `--fix <file>` if the fix file is somewhere else. The tensors go in the same way the new converter writes them (4 dimensions plus the shape in the metadata), so the model loads exactly as with the 5D tensors older versions wrote. Older versions of this script fail with NumPy 2.5 or newer (`only 0-dimensional arrays can be converted to Python scalars`); this one doesn't. Delete the fix file once the model is done.

> [!NOTE]
> Do not quantize SDXL / SD1 / other Conv2D heavy models. If you do, make sure to **extract the UNET model first**.
>This should be obvious, but also don't use the resulting llama-quantize binary with LLMs.
