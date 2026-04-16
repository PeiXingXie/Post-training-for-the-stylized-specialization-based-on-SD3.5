from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from datetime import timedelta


@dataclass(frozen=True)
class DistState:
    accelerator: Accelerator

    @property
    def rank(self) -> int:
        return int(self.accelerator.process_index)

    @property
    def world_size(self) -> int:
        return int(self.accelerator.num_processes)

    @property
    def local_rank(self) -> int:
        return int(self.accelerator.local_process_index)

    @property
    def device(self) -> torch.device:
        return self.accelerator.device

    @property
    def is_main_process(self) -> bool:
        return bool(self.accelerator.is_main_process)

    @property
    def is_local_main_process(self) -> bool:
        return bool(self.accelerator.is_local_main_process)

    def barrier(self) -> None:
        self.accelerator.wait_for_everyone()

    def reduce(self, tensor: torch.Tensor, *, reduction: str = "mean") -> torch.Tensor:
        return self.accelerator.reduce(tensor, reduction=reduction)

    def gather_for_metrics(self, x: Any):
        return self.accelerator.gather_for_metrics(x)


def init_distributed(
    *,
    mixed_precision: str,
    ddp: bool = True,
    ddp_timeout_sec: int = 1800,
    grad_accum_steps: int = 1,
) -> DistState:
    kwargs_handlers = []
    if ddp:
        kwargs_handlers = [
            InitProcessGroupKwargs(timeout=timedelta(seconds=int(ddp_timeout_sec))),
            DistributedDataParallelKwargs(broadcast_buffers=False),
        ]
    acc = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=max(1, int(grad_accum_steps)),
        kwargs_handlers=kwargs_handlers,
    )
    return DistState(accelerator=acc)


def main_process_first(dist: DistState):
    return dist.accelerator.main_process_first()


def only_main_process(dist: DistState) -> bool:
    return dist.is_main_process


def maybe_print(dist: DistState, *args, **kwargs) -> None:
    if dist.is_main_process:
        print(*args, **kwargs)

