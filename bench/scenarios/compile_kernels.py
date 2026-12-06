# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""compile_dequant on every quant type: v0.1.3's process-wide switch (Unet Loader (GGUF/Advanced)
compile_dequant=True) compiles each type's block dequant function with torch.compile. These outputs, on the
kernels corpus, are what the GGUF Legacy Processing node must reproduce once compile_dequant uses precise
kernels by default (exception E5). The first call per type and device runs eagerly, so each case is called
twice and the second (compiled) result is kept. CPU needs GGUF_TEST_COMPILE=1 (inductor's C++ backend)."""
import os

import corpus
from scenarios._util import NATIVE, err, out

# (compute dtype, output dtype): the kernel's native precision cast to fp16 / fp32, and bf16 throughout
COMBOS = [("none", "f16"), ("none", "f32"), ("bf16", "bf16")]


def compile_kernels(ctx):
    torch, gguf, side = ctx.torch, ctx.gguf, ctx.side
    if ctx.device == "cpu" and os.environ.get("GGUF_TEST_COMPILE") != "1":
        return {}, {"skipped": "CPU inductor runs only with GGUF_TEST_COMPILE=1"}
    dq = side.dequant
    if not hasattr(dq, "set_compile_dequant"):
        return {}, {"errors": {"all": "no dequant.set_compile_dequant"}}
    dtypes = {"none": None, "f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}
    tensors, meta = {}, {"errors": {}}
    before = dq.get_compile_dequant() if hasattr(dq, "get_compile_dequant") else False
    torch._dynamo.reset()
    try:
        dq.set_compile_dequant(True)
        for qt in sorted(gguf.GGML_QUANT_SIZES, key=int):
            if qt.name in NATIVE:
                continue
            block, _ = gguf.GGML_QUANT_SIZES[qt]
            for kind in ("sane", "special"):
                raw = corpus.kernel_blocks(gguf, qt, kind)
                if raw is None:
                    continue
                t = side.ops.GGMLTensor(torch.from_numpy(raw.copy()).to(ctx.device), tensor_type=qt,
                                        tensor_shape=torch.Size((raw.shape[0], block)))
                for cname, oname in COMBOS:
                    key = f"{qt.name}/{kind}/{cname}->{oname}"
                    try:
                        dq.dequantize_tensor(t, dtype=dtypes[oname], dequant_dtype=dtypes[cname])
                        tensors[key] = out(dq.dequantize_tensor(t, dtype=dtypes[oname], dequant_dtype=dtypes[cname]), torch)
                    except Exception as e:
                        meta["errors"][key] = err(e)
    finally:
        dq.set_compile_dequant(before)
        torch._dynamo.reset()
    return tensors, meta
