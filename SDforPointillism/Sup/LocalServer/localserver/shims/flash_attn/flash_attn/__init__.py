"""
flash_attn shim for vLLM compatibility.

Some environments have a broken `flash_attn` wheel (e.g. undefined symbols due to
Torch/CUDA mismatch). vLLM's rotary embedding path may import:
`from flash_attn.ops.triton.rotary import apply_rotary`

This shim provides that module path without importing any CUDA extension.
It delegates to vLLM's vendored implementation at `vllm.vllm_flash_attn`.
"""

__all__ = []

