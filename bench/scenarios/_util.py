# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""Helpers shared by the comparator scenarios."""
import hashlib

NATIVE = {"F32", "F16", "F64", "I8", "I16", "I32", "I64"}


def sha(t, torch):
    b = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:20]


def err(e):
    return f"{type(e).__name__}: {e}"[:400]


def out(t, torch):
    """A result tensor as a plain, contiguous CPU copy (safe to save, detached from the pack's classes)."""
    return torch.Tensor(t).detach().cpu().contiguous().clone()


# ---------------------------------------------------------------------------------------------------
# small GGUF models for the layer / LoRA / compile / interop scenarios
# ---------------------------------------------------------------------------------------------------

def quant_weight(ctx, qname, shape, seed, scale=0.05):
    """A GGMLTensor with logical `shape`: quantized with gguf-py over rows of shape[0] (as converters store
    reshaped tensors), sane random blocks for types gguf-py cannot quantize, plain data for F32/F16."""
    import numpy as np
    import corpus
    torch, gguf = ctx.torch, ctx.gguf
    qt = getattr(gguf.GGMLQuantizationType, qname)
    rows = shape[0] if len(shape) > 1 else 1
    cols = int(np.prod(shape[1:])) if len(shape) > 1 else shape[0]
    x = (np.random.default_rng(seed).standard_normal((rows, cols)) * scale).astype(np.float32)
    if qname in ("F32", "F16"):
        data = torch.from_numpy(x.reshape(shape) if qname == "F32" else x.astype(np.float16).reshape(shape))
    else:
        try:
            raw = gguf.quants.quantize(x, qt)
        except NotImplementedError:
            block, size = gguf.GGML_QUANT_SIZES[qt]
            raw = corpus.kernel_blocks(gguf, qt, "sane", n_blocks=rows * cols // block, seed=seed).reshape(rows, cols // block * size)
        data = torch.from_numpy(np.ascontiguousarray(raw))
    return ctx.side.ops.GGMLTensor(data, tensor_type=qt, tensor_shape=torch.Size(shape))


def make_net(ctx, seed=0):
    """lin1 Q4_K + F32 bias, lin2 Q8_0, lin3 F16 (unquantized GGUF weight) + bias, conv Q8_0 + bias.
    `seed` gives another set of weights (a second model to merge with)."""
    torch, ops = ctx.torch, ctx.side.ops.GGMLOps

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin1 = ops.Linear(256, 96)
            self.lin2 = ops.Linear(96, 64, bias=False)
            self.lin3 = ops.Linear(64, 64)
            self.conv = ops.Conv2d(32, 8, 3, padding=1)

        def forward(self, x, img):
            h = torch.nn.functional.gelu(self.lin1(x))
            h = torch.nn.functional.gelu(self.lin2(h))
            return self.lin3(h), self.conv(img)

    net = Net()
    qw = lambda q, s, k: quant_weight(ctx, q, s, k + seed)  # noqa: E731
    net.load_state_dict({"lin1.weight": qw("Q4_K", (96, 256), 1), "lin1.bias": qw("F32", (96,), 2),
                         "lin2.weight": qw("Q8_0", (64, 96), 3), "lin3.weight": qw("F16", (64, 64), 4),
                         "lin3.bias": qw("F32", (64,), 5), "conv.weight": qw("Q8_0", (8, 32, 3, 3), 6),
                         "conv.bias": qw("F32", (8,), 7)}, strict=False)
    return net


def net_inputs(ctx, dtype, seed=11):
    torch = ctx.torch
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(3, 256, generator=g).to(ctx.device, dtype)
    img = torch.randn(1, 32, 6, 6, generator=g).to(ctx.device, dtype)
    return x, img


KEY_MAP = {"lin1": "lin1.weight", "lin2": "lin2.weight", "lin3": "lin3.weight", "conv": "conv.weight",
           "lin1_q": ("lin1.weight", (0, 0, 48)), "lin1_k": ("lin1.weight", (0, 48, 48))}


def lora_dicts(torch):
    g = torch.Generator().manual_seed(99)
    r = lambda *s: torch.randn(*s, generator=g) * 0.05  # noqa: E731
    return {
        "lora": {"lin1.lora_up.weight": r(96, 4), "lin1.lora_down.weight": r(4, 256), "lin1.alpha": torch.tensor(2.0),
                 "lin3.lora_up.weight": r(64, 4), "lin3.lora_down.weight": r(4, 64),
                 "conv.lora_up.weight": r(8, 4, 1, 1), "conv.lora_down.weight": r(4, 32, 3, 3)},
        "loha": {"lin2.hada_w1_a": r(64, 4), "lin2.hada_w1_b": r(4, 96), "lin2.hada_w2_a": r(64, 4), "lin2.hada_w2_b": r(4, 96),
                 "lin2.alpha": torch.tensor(4.0)},
        "lokr": {"lin3.lokr_w1": r(8, 8), "lin3.lokr_w2": r(8, 8), "lin2.lokr_w1": r(8, 8), "lin2.lokr_w2": r(8, 12)},
        "dora": {"lin1.lora_up.weight": r(96, 4), "lin1.lora_down.weight": r(4, 256), "lin1.dora_scale": r(96, 1).abs() + 1},
        "oft": {"lin2.oft_blocks": r(4, 16, 16)},
        # BOFT compares alpha with 0 unconditionally: without an alpha key ComfyUI logs an error and skips it
        "boft": {"lin2.oft_blocks": r(2, 4, 16, 16), "lin2.alpha": torch.tensor(0.0)},
        "glora": {"lin2.a1.weight": r(4, 96), "lin2.a2.weight": r(96, 4), "lin2.b1.weight": r(4, 96), "lin2.b2.weight": r(64, 4)},
        "diff": {"lin2.diff": r(64, 96), "lin1.diff": r(96, 256), "lin1.diff_b": r(96)},
        "set": {"lin3.set_weight": r(64, 64)},
        "offsets": {"lin1_q.lora_up.weight": r(48, 4), "lin1_q.lora_down.weight": r(4, 256),
                    "lin1_k.lora_up.weight": r(48, 4), "lin1_k.lora_down.weight": r(4, 256)},
    }


def patched_outputs(ctx, loras, dtype, patch_on_device=False, lowvram_bytes=0, with_info=False):
    """Run make_net() through the pack's GGUFModelPatcher with `loras` [(name, strength)] applied.
    lowvram_bytes > 0 loads the model partially, as ComfyUI does when it does not fit: layers past that budget
    stay on the offload device and take ComfyUI's lowvram path."""
    import comfy.lora
    torch = ctx.torch
    net = make_net(ctx)
    patcher = ctx.side.nodes.GGUFModelPatcher(net, load_device=torch.device(ctx.device), offload_device=torch.device("cpu"))
    patcher.patch_on_device = patch_on_device
    if hasattr(patcher, "gguf_options"):  # 0.2: a loader hands its options to the model as well (per model, E1)
        L = ctx.side.ops.GGMLOps.Linear
        patcher.gguf_options = patcher.gguf_options._replace(dequant_dtype=L.dequant_dtype, patch_dtype=L.patch_dtype)
    dicts = lora_dicts(torch)
    for name, strength in loras:
        patcher.add_patches(comfy.lora.load_lora(dicts[name], KEY_MAP, log_missing=False), strength)
    patcher.patch_model(device_to=torch.device(ctx.device), lowvram_model_memory=lowvram_bytes)
    info = {"model_lowvram": bool(getattr(net, "model_lowvram", False)), "lowvram_patches": int(patcher.lowvram_patch_counter())}
    try:
        with torch.no_grad():
            y = net(*net_inputs(ctx, dtype))
        return (*y, info) if with_info else y
    finally:
        patcher.unpatch_model(device_to=torch.device("cpu"))


def module_from_sd(torch, ops, sd):
    """GGML layers for the 1-D..5-D weights of a state dict (as a model built with these custom ops would
    hold them), other tensors as buffers; the weights are loaded through the layers' own loading code."""
    root, layer_keys = torch.nn.Module(), {}

    def parent(path):
        m = root
        for p in path:
            if p not in m._modules:
                m.add_module(p, torch.nn.Module())
            m = m._modules[p]
        return m

    for k in sorted(sd):
        v = sd[k]
        *path, leaf = k.split(".")
        shape = list(getattr(v, "tensor_shape", getattr(v, "shape", ())))
        if leaf == "weight" and path and len(shape) in (2, 3, 4, 5):
            bias = ".".join(path + ["bias"]) in sd
            if len(shape) == 2:
                layer = ops.Linear(shape[1], shape[0], bias=bias)
            else:
                conv = {3: ops.Conv1d, 4: ops.Conv2d, 5: ops.Conv3d}[len(shape)]
                layer = conv(shape[1], shape[0], tuple(shape[2:]), bias=bias)
            holder = parent(path[:-1])
            holder.add_module(path[-1], layer)
            layer_keys[k] = v
            if bias:
                layer_keys[".".join(path + ["bias"])] = sd[".".join(path + ["bias"])]
    for k in sorted(sd):
        if k not in layer_keys:
            *path, leaf = k.split(".")
            if isinstance(sd[k], torch.Tensor):
                parent(path).register_buffer(leaf, sd[k])
    root.load_state_dict(layer_keys, strict=False)
    return root
