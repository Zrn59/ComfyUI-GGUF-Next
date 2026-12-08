# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""The 0.2 core (PLAN.md §4.4): format/ (the GGUF reader, usable on its own), kernels/, classic/, dynamic/, options.py,
mappings.py (which tensors view a GGUF file). Nothing here imports the root modules; kernels/lora.py imports ComfyUI,
dynamic/fileslice.py inside its functions."""
