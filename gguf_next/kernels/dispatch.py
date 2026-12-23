# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Which implementation of an operation runs (PLAN.md §4.5): the reference (0.1.3's or ComfyUI's eager PyTorch ops)
or a faster kernel that gives the same bits.

- Tracing rule (§9 D9): while torch.compile traces, always the reference, so a compiled graph is 0.1.3's until M6
  ships the Legacy node; inductor then fuses the reference ops as it did in 0.1.3.
- Self-check gate: before a fast kernel first runs on a device for a dtype, it runs on a probe of ordinary and
  special values (inf, NaN, signed zero, subnormals, extreme scales) next to the reference, and every output must
  match bit for bit. Otherwise, or when the kernel can't be built or launched (no Triton, ROCm differences, an old
  GPU), that device and dtype use the reference for the rest of the session, after one warning.
"""
import importlib.util
import logging
import threading

import torch

# Triton itself is imported only when a kernel is first built (it adds about a second to ComfyUI's start-up);
# absent on Windows without triton-windows and on macOS
HAS_TRITON = importlib.util.find_spec("triton") is not None

_compiler_is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_dynamo_is_compiling = getattr(getattr(torch, "_dynamo", None), "is_compiling", None)


def is_compiling():
    """True while torch.compile (dynamo) traces the calling code."""
    if _compiler_is_compiling is not None:
        return _compiler_is_compiling()
    return bool(_dynamo_is_compiling and _dynamo_is_compiling())


def is_oom(e):
    """Out of memory, in any of the ways torch reports it: no verdict on a kernel."""
    return isinstance(e, getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)) or "out of memory" in str(e).lower()


def retry_oom(f, device):
    """f(), once more after an out-of-memory error with torch's cached memory given back: on a nearly full card the
    cache can hold the space in pieces too small for this call."""
    try:
        return f()
    except Exception as e:
        if device.type != "cuda" or not is_oom(e):
            raise
    torch.cuda.empty_cache()  # outside the handler, which keeps the failed call's tensors alive
    return f()


def _describe(parts):
    return ", ".join(getattr(p, "name", None) or str(p).replace("torch.", "") for p in parts)


class Gate:
    """May the fast kernel `name` run for this key: a device, then whatever else selects a variant (dtype, quant
    type, ...)? The first ask for a key runs probe(device, *rest), which returns None when the kernel matches the
    reference bit for bit, else a short reason."""

    def __init__(self, name, probe):
        self.name, self._probe = name, probe
        self._state, self._lock = {}, threading.Lock()

    def allowed(self, device, *rest):
        key = (str(device), *rest)
        ok = self._state.get(key)
        if ok is None:
            with self._lock:
                ok = self._state.get(key)
                if ok is None:
                    try:
                        reason = self._probe(torch.device(device), *rest)
                    except Exception as e:  # the kernel can't be built or launched here
                        if is_oom(e):  # says nothing about the kernel: the reference now, another probe next time
                            return False
                        reason = f"{type(e).__name__}: {e}"
                    ok = reason is None
                    if not ok:
                        logging.warning(f"ComfyUI-GGUF: the fast {self.name} kernel is off on {device} for "
                                        f"{_describe(rest)} ({reason[:300]}); using the reference ops, same results")
                    self._state[key] = ok
        return ok

    def disable(self, device, *rest, reason=""):
        """A kernel that passed its probe failed later (a launch error): the reference from now on."""
        key = (str(device), *rest)
        if self._state.get(key) is not False:
            logging.warning(f"ComfyUI-GGUF: the fast {self.name} kernel failed on {device} for {_describe(rest)} "
                            f"({str(reason)[:300]}); using the reference ops from now on")
        self._state[key] = False

    def state(self):
        return dict(self._state)
