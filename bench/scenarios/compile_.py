# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""torch.compile of a GGUF model as ComfyUI's TorchCompileModel does it (inductor, default mode), and v0.1.3's
compile_dequant option (compiled block dequant functions, eager model). Both sides must match bit for bit;
the fp32 outputs (same input values, fp32 compute) give the distance-to-fp32 figures that exceptions E4
(new kernels under compile) and E5 (precise kernels for compile_dequant) are later held against.
CPU needs GGUF_TEST_COMPILE=1 (inductor's C++ backend)."""
import os

from scenarios._util import err, make_net, net_inputs, out


def _max_err(y, ref, torch):
    return [float((a.float() - b.float()).abs().max()) for a, b in zip(y, ref)]


def compile(ctx):
    torch = ctx.torch
    if ctx.device == "cpu" and os.environ.get("GGUF_TEST_COMPILE") != "1":
        return {}, {"skipped": "CPU inductor runs only with GGUF_TEST_COMPILE=1"}
    tensors, meta = {}, {"errors": {}, "max_abs_err_vs_fp32": {}}
    dtype = torch.float16 if ctx.device == "cuda" else torch.bfloat16
    net = make_net(ctx).to(ctx.device)
    inputs = net_inputs(ctx, dtype)
    with torch.no_grad():
        ref = net(*(x.float() for x in inputs))
        tensors["fp32/lin"], tensors["fp32/conv"] = out(ref[0], torch), out(ref[1], torch)
        eager = net(*inputs)
        tensors["eager/lin"], tensors["eager/conv"] = out(eager[0], torch), out(eager[1], torch)
        meta["max_abs_err_vs_fp32"]["eager"] = _max_err(eager, ref, torch)
        torch._dynamo.reset()
        try:
            compiled = torch.compile(net, backend="inductor")
            for run in ("first", "again"):
                y = compiled(*inputs)
                tensors[f"compiled_{run}/lin"], tensors[f"compiled_{run}/conv"] = out(y[0], torch), out(y[1], torch)
            meta["max_abs_err_vs_fp32"]["compiled"] = _max_err(y, ref, torch)
        except Exception as e:
            meta["errors"]["compile"] = err(e)
        torch._dynamo.reset()
        # v0.1.3: a process-wide switch in dequant.py, set by Unet Loader (GGUF/Advanced) compile_dequant=True
        dq = ctx.side.dequant
        if hasattr(dq, "set_compile_dequant"):
            try:
                dq.set_compile_dequant(True)
                for run in ("first", "again"):  # the first call per device may run eager
                    y = net(*inputs)
                    tensors[f"compile_dequant_{run}/lin"], tensors[f"compile_dequant_{run}/conv"] = out(y[0], torch), out(y[1], torch)
                meta["max_abs_err_vs_fp32"]["compile_dequant"] = _max_err(y, ref, torch)
            except Exception as e:
                meta["errors"]["compile_dequant"] = err(e)
            finally:
                dq.set_compile_dequant(False)
        else:
            meta["errors"]["compile_dequant"] = "no dequant.set_compile_dequant"
    meta["note"] = "compiled vs eager differ by design (inductor fuses the dequant ops); both sides must match each other"
    return tensors, meta
