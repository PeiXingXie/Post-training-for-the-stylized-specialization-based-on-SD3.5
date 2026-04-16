from __future__ import annotations

import gc
from typing import Iterable

import torch


def free_tensors(*objs) -> None:
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def assert_no_oom(e: Exception) -> None:
    # 任务书要求：OOM 直接报错并停止训练（不吞异常）
    if isinstance(e, torch.cuda.OutOfMemoryError):
        raise

