# Third-party notices

ComfyUI-GGUF-Next is licensed under the Apache License 2.0 (see `LICENSE` and `NOTICE`). It contains material derived from the projects below, whose licenses require the following notices to be kept.

## gguf-py and ggml / llama.cpp: MIT License

Used for:

- `dequant.py`: the torch dequantization kernels are ports of the numpy reference implementations in gguf-py (`gguf/quants.py`) and ggml (`ggml-quants.c`). The kernels include the IQ4 / FP4 value tables.
- `gguf_next/format/qtypes.py` and `gguf_next/format/iq_tables.py`: ggml's tensor type ids and block sizes, and the IQ quants' sign table and codebook grids, as gguf-py 0.19.0 ships them (`gguf/constants.py`, `gguf/quants.py`). `tests/test_format.py` checks them against the installed gguf-py.
- `tools/lcpp.patch`: a patch against the llama.cpp source tree. Since 0.2 it is generated from `tools/lcpp.patch.in`, the same patch with its architecture lists left as placeholders.
- `loader.py`: GPT-OSS's pre-tokenizer pattern is the one llama.cpp uses for o200k ("gpt-4o"), and the names of Gemma 4's vision tower tensors in llama.cpp's `mmproj` files come from gguf-py's tensor map (`gguf/tensor_mapping.py`).

```
MIT License

Copyright (c) 2023 Georgi Gerganov
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ComfyUI-GGUF (city96) and leejet/ComfyUI-GGUF: Apache License 2.0

This repository is a fork of both. Their license is the same as this project's (`LICENSE`), and the attribution is in `NOTICE`.

## comfy_kitchen (Comfy-Org): Apache License 2.0

- `dequant.py`: `regular_hadamard()` and the INT8 ConvRot un-rotation follow `comfy_kitchen/tensor/int8_utils.py` (the normalized regular Hadamard matrix built from Kronecker powers of a 4x4 block, applied per input group), so that ComfyUI-native INT8 ConvRot weights stored in GGUF files dequantize exactly as ComfyUI's reference does.

## molbal/ComfyUI-GGUF and Nif00/ComfyUI-GGUF: Apache License 2.0

- `loader.py`: the reading of molbal's `comfy.gguf.quant.*` ConvRot formats (Q8_CR, Q4_CR, Q4_CR_L, Q1_CR_XL), the Gemma 4 llama.cpp key map, the raw-byte tokenizer keys and the Qwen3-VL detection placeholders follow molbal/ComfyUI-GGUF. The Gemma 4 tokenizer.json layout matches the one Nif00/ComfyUI-GGUF rebuilds. The Qwen3.5 key map and corrections are ported from leejet/ComfyUI-GGUF (see above).

## Runtime dependencies (not bundled)

| Package | License | Notes |
|---|---|---|
| `gguf` | MIT | required |
| `sentencepiece` | Apache-2.0 | already a ComfyUI dependency |
| `protobuf` | BSD-3-Clause | optional, only for rebuilding T5 / Gemma tokenizers |
| `torch`, `numpy`, `transformers` | BSD / BSD / Apache-2.0 | provided by ComfyUI, not installed by this package |
