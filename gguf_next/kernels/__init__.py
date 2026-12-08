# ComfyUI-GGUF-Next || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""Kernels (PLAN.md §4.5): dispatch.py (tracing rule, self-check gate), lora_tail.py (exact fused LoRA tail),
lora.py (comfy.lora.calculate_weight with that tail; the only module here that imports ComfyUI)."""
