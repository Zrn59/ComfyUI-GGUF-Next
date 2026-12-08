# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""The dynamic VRAM backend (PLAN.md §4.3, M7): fileslice.py, GGUF weights as file slices that ComfyUI's dynamic
VRAM loader (comfy-aimdo) reads straight from the file. The layout itself is still the root dynamic.py."""
