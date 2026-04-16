from __future__ import annotations

# Delegate to vLLM's vendored flash-attn rotary implementation (pure python + triton).
from vllm.vllm_flash_attn.ops.triton.rotary import apply_rotary  # noqa: F401

__all__ = ["apply_rotary"]

