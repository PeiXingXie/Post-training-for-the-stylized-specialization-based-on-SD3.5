from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_random_state_all"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])
    torch.set_rng_state(state["torch_random_state"])
    if torch.cuda.is_available() and "torch_cuda_random_state_all" in state:
        # The checkpoint may be created with a different CUDA_VISIBLE_DEVICES set (different
        # number/order of visible GPUs). Restore as much as possible without crashing.
        cuda_states = state["torch_cuda_random_state_all"]
        try:
            if isinstance(cuda_states, (list, tuple)):
                n = int(torch.cuda.device_count())
                m = int(len(cuda_states))
                k = min(n, m)
                for i in range(k):
                    torch.cuda.set_rng_state(cuda_states[i], device=i)
            else:
                # Fallback to PyTorch default behavior (may raise if mismatched)
                torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            # RNG mismatch should not block training resume.
            pass

