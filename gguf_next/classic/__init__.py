# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""The classic backend (PLAN.md §4.3): offload.py, the RAM side of loading and unloading GGUF models (heap trim,
mmap release, restore on unload, read-ahead). Imports neither ComfyUI nor the root modules."""
