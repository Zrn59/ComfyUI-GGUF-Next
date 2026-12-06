# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""Every GGML layer type with quantized weights, every input dtype, the loader's dequant_dtype options."""
from scenarios._util import err, out, quant_weight


def layers(ctx):
    torch, ops = ctx.torch, ctx.side.ops.GGMLOps
    cuda = ctx.device == "cuda"
    tensors, meta = {}, {"errors": {}}
    dtypes = {"f32": torch.float32, "bf16": torch.bfloat16, **({"f16": torch.float16} if cuda else {})}
    L = ops.Linear
    specs = [
        ("linear_q4_k", lambda: L(256, 64), {"weight": ("Q4_K", (64, 256)), "bias": ("F32", (64,))}, (3, 256)),
        ("linear_q6_k", lambda: L(256, 64, bias=False), {"weight": ("Q6_K", (64, 256))}, (3, 256)),
        ("linear_iq4_xs", lambda: L(256, 64, bias=False), {"weight": ("IQ4_XS", (64, 256))}, (3, 256)),
        ("linear_q8_0", lambda: L(64, 32), {"weight": ("Q8_0", (32, 64)), "bias": ("F32", (32,))}, (3, 64)),
        ("linear_q5_1", lambda: L(64, 32, bias=False), {"weight": ("Q5_1", (32, 64))}, (3, 64)),
        ("linear_bf16", lambda: L(64, 32, bias=False), {"weight": ("BF16", (32, 64))}, (3, 64)),
        ("linear_f16", lambda: L(64, 32), {"weight": ("F16", (32, 64)), "bias": ("F32", (32,))}, (3, 64)),
        ("conv1d_q8_0", lambda: ops.Conv1d(32, 16, 3, padding=1), {"weight": ("Q8_0", (16, 32, 3)), "bias": ("F32", (16,))}, (2, 32, 10)),
        ("conv2d_q8_0", lambda: ops.Conv2d(32, 16, 3, padding=1), {"weight": ("Q8_0", (16, 32, 3, 3)), "bias": ("F32", (16,))}, (1, 32, 6, 6)),
        ("conv3d_q8_0", lambda: ops.Conv3d(32, 16, 1, bias=False), {"weight": ("Q8_0", (16, 32, 1, 1, 1))}, (1, 32, 2, 3, 3)),
        ("convt1d_q8_0", lambda: ops.ConvTranspose1d(32, 16, 4, stride=2, bias=False), {"weight": ("Q8_0", (32, 16, 4))}, (1, 32, 5)),
        ("convt2d_q8_0", lambda: ops.ConvTranspose2d(32, 16, 2, stride=2, bias=False), {"weight": ("Q8_0", (32, 16, 2, 2))}, (1, 32, 3, 3)),
        ("layernorm_bf16", lambda: ops.LayerNorm(64), {"weight": ("BF16", (64,)), "bias": ("BF16", (64,))}, (3, 64)),
        ("groupnorm_bf16", lambda: ops.GroupNorm(8, 64), {"weight": ("BF16", (64,)), "bias": ("F32", (64,))}, (2, 64, 4, 4)),
    ]
    if hasattr(ops, "RMSNorm"):
        specs.append(("rmsnorm_bf16", lambda: ops.RMSNorm(64, eps=1e-6), {"weight": ("BF16", (64,))}, (3, 64)))
    saved = (L.dequant_dtype, L.patch_dtype)
    try:
        for i, (name, make, weights, xshape) in enumerate(specs):
            layer = make()
            layer.load_state_dict({k: quant_weight(ctx, q, s, 100 * i + j) for j, (k, (q, s)) in enumerate(weights.items())}, strict=False)
            layer.to(ctx.device)
            options = [None, "target", torch.float32, torch.bfloat16] if name.startswith("linear") else [None]
            for dname, dtype in dtypes.items():
                g = torch.Generator().manual_seed(1000 + i)
                x = torch.randn(xshape, generator=g).to(ctx.device, dtype)
                for opt in options:
                    L.dequant_dtype = opt
                    key = f"{name}/{dname}/dequant={opt}"
                    try:
                        with torch.no_grad():
                            tensors[key] = out(layer(x), torch)
                    except Exception as e:
                        meta["errors"][key] = err(e)
        L.dequant_dtype = None
        # embeddings: quantized row gather, every out_dtype, host_rows
        for qname, dim in (("Q8_0", 64), ("Q4_K", 256)):
            emb = ops.Embedding(1000, dim)
            emb.load_state_dict({"weight": quant_weight(ctx, qname, (1000, dim), 77)}, strict=False)
            emb.to(ctx.device)
            ids = torch.tensor([[0, 5, 999], [17, 17, 3]], device=ctx.device)
            for oname, od in (("none", None), ("f16", torch.float16), ("bf16", torch.bfloat16), ("f32", torch.float32)):
                key = f"embedding_{qname}/out={oname}"
                try:
                    with torch.no_grad():
                        tensors[key] = out(emb(ids, out_dtype=od), torch)
                except Exception as e:
                    meta["errors"][key] = err(e)
            if hasattr(emb, "host_rows"):
                try:
                    tensors[f"embedding_{qname}/host_rows"] = out(emb.host_rows(ids), torch)
                except Exception as e:
                    meta["errors"][f"embedding_{qname}/host_rows"] = err(e)
        # the module-level cast (core models read weights through comfy.ops.cast_bias_weight)
        import comfy.ops
        lin = L(256, 64)
        lin.load_state_dict({"weight": quant_weight(ctx, "Q4_K", (64, 256), 5), "bias": quant_weight(ctx, "F32", (64,), 6)}, strict=False)
        lin.to(ctx.device)
        for dname, dtype in dtypes.items():
            x = torch.ones(1, 256, device=ctx.device, dtype=dtype)
            w, b = comfy.ops.cast_bias_weight(lin, x)[:2]
            tensors[f"module_cast/{dname}/weight"], tensors[f"module_cast/{dname}/bias"] = out(w, torch), out(b, torch)
    finally:
        L.dequant_dtype, L.patch_dtype = saved
    return tensors, meta
