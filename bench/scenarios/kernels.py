# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""Every quant type x {sane, random, special} blocks x compute dtype x output dtype, via dequantize_tensor."""
import corpus
from scenarios._util import NATIVE, err


# ---------------------------------------------------------------------------------------------------
# kernels: every quant type x {sane, random, special} blocks x compute dtype x output dtype
# ---------------------------------------------------------------------------------------------------

def kernels(ctx):
    torch, gguf, side = ctx.torch, ctx.gguf, ctx.side
    computes = {"none": None, "f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}
    outputs = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}
    combos = [("none", None)] + [(c, o) for c in computes for o in outputs]
    tensors, meta = {}, {"errors": {}}
    for qt in sorted(gguf.GGML_QUANT_SIZES, key=int):
        if qt.name in NATIVE:
            continue
        block, _ = gguf.GGML_QUANT_SIZES[qt]
        for kind in corpus.KINDS:
            raw = corpus.kernel_blocks(gguf, qt, kind)
            if raw is None:
                continue
            data = torch.from_numpy(raw.copy()).to(ctx.device)
            t = side.ops.GGMLTensor(data, tensor_type=qt, tensor_shape=torch.Size((raw.shape[0], block)))
            for cname, oname in combos:
                key = f"{qt.name}/{kind}/{cname}->{oname or 'native'}"
                try:
                    y = side.dequant.dequantize_tensor(t, dtype=outputs.get(oname), dequant_dtype=computes[cname])
                    tensors[key] = torch.Tensor(y).detach().cpu().contiguous().clone()
                except Exception as e:
                    meta["errors"][key] = err(e)
    return tensors, meta


