## Converting initial model

To convert your initial safetensors/ckpt model to FP16/BF16 GGUF, run the following command:

```
python convert.py --src E:\models\unet\flux1-dev.safetensors
```
Make sure `gguf>=0.13.0` is installed for this step. Optionally, specify the output gguf file with the `--dst` arg.

If the architecture isn't recognized, you can force an arch string with `--arch <name>` (e.g. `--arch my_dit`). ComfyUI detects the actual model from the tensor names when loading, so the string is mostly informational.

> [!NOTE]  
> Do not use the diffusers UNET format for flux, it won't work, use the default/reference checkpoint key format. This is due to q/k/v being merged into one qkv key.
> You can convert it by loading it in ComfyUI and saving it using the built-in "ModelSave" node.

> [!WARNING] 
> For hunyuan video/wan 2.1, you will see a warning about 5D tensors. This means the script will save a **non functional** model to disk first, that you can quantize. I recommend saving these in a separate `raw` folder to avoid confusion.
> 
> After quantization, you will have to run `fix_5d_tensor.py` manually to add back the missing key that was saved by the conversion code.

## Quantizing using custom llama.cpp

Depending on your git settings, you may need to run the following script first in order to make sure the patch file is valid. It will convert Windows (CRLF) line endings to Unix (LF) ones.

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

The patch targets llama.cpp `v1.1.0` (since ComfyUI-GGUF-Next 0.1.3; before that it was `b3962`). It may not apply to other versions.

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

You can extract the patch again with `git diff > ../lcpp.patch` from the `llama.cpp` folder if you wish to change something and contribute back.

> [!WARNING] 
> For hunyuan video/wan 2.1, you will have to run `fix_5d_tensor.py` after the quantization step is done.
>
> Example usage:  `fix_5d_tensors.py --src E:\models\video\raw\wan2.1-t2v-1.3b-Q8_0.gguf --dst E:\models\video\wan2.1-t2v-1.3b-Q8_0.gguf`
>
> By default, this also saves a `fix_5d_tensors_[arch].safetensors` file in the `ComfyUI-GGUF/tools` folder, it's recommended to delete this after all models have been converted.

> [!NOTE]
> Do not quantize SDXL / SD1 / other Conv2D heavy models. If you do, make sure to **extract the UNET model first**.
>This should be obvious, but also don't use the resulting llama-quantize binary with LLMs.
