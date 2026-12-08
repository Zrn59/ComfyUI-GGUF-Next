# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""The architecture registry (PLAN.md §4.4, §4.9, M10): diffusion.py, the fingerprints tools/convert.py writes the
architecture string from and the loader detects it with; text.py, how each llama.cpp text-encoder family becomes
ComfyUI's state dict; lcpp.py, the architectures tools/lcpp.patch teaches llama-quantize (M12). Data only: the loader
and the tools run it. Imports neither ComfyUI nor the root modules."""
