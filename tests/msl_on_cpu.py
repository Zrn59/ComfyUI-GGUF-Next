# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""
Runs the pack's Metal kernels without a Mac: their source, unchanged, is compiled as C++ behind a few definitions
(address spaces, half, as_type) and called once per thread position. Stands in for torch.mps.compile_shader in the
tests. It checks the arithmetic and the indexing; that Metal itself accepts the source and computes the same is checked
on Macs (CI, and each kernel's own probe).
"""
import ctypes
import re
import shutil
import subprocess
import sys

import torch

PRELUDE = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#pragma STDC FP_CONTRACT OFF
typedef _Float16 half; typedef unsigned char uchar; typedef unsigned short ushort; typedef unsigned int uint;
typedef unsigned long ulong;
#define device
#define thread
#define constant const
#define kernel extern "C"
namespace metal {
template <class T, class U> static inline T as_type(U u) { static_assert(sizeof(T) == sizeof(U)); T t; std::memcpy(&t, &u, sizeof t); return t; }
static inline float clamp(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }
static inline float max(float a, float b) { return a > b ? a : b; }
using std::floor; using std::fabs;
}
"""


def compiler():
    for name in ("g++", "clang++"):
        if shutil.which(name):
            return name
    return None


class Library:
    def __init__(self, source, folder):
        body = re.sub(r"\[\[.*?\]\]", "", source.replace("#include <metal_stdlib>", "")).replace("#pragma METAL fp contract(off)", "")
        body = re.sub(r"\\\n", " ", body)
        names = re.findall(r"kernel void (\w+)\(", body)
        for t in re.findall(r"^GGUF_KERNELS\((\w+)\)", body, re.M):
            names += [f"gguf_{t}_f16", f"gguf_{t}_bf16"]
        cpp, so = folder / "kernels.cpp", folder / "kernels.so"
        cpp.write_text(PRELUDE + body)
        # half math rounds after every operation, as on a GPU (gcc would keep float between them)
        rounding = ["-fexcess-precision=16"] if compiler() == "g++" and sys.platform != "darwin" else []
        subprocess.run([compiler(), "-std=c++17", "-O2", "-ffp-contract=off", "-fsigned-char", "-shared", "-fPIC", "-w",
                        *rounding, str(cpp), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
        for name in names:
            if hasattr(lib, name):
                setattr(self, name, self._kernel(getattr(lib, name)))

    @staticmethod
    def _kernel(f):
        def run(*args, threads):
            assert all(isinstance(a, torch.Tensor) and a.is_contiguous() for a in args)
            pointers = [ctypes.c_void_p(a.data_ptr()) for a in args]
            for i in range(threads[0]):
                f(*pointers, ctypes.c_uint(i))
        return run
