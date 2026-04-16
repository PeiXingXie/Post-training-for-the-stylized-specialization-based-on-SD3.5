from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import inspect

from .lora import get_lora_state_dict, set_lora_state_dict


@dataclass
class OldPolicySnapshot:
    step: int
    lora_state: dict


class OldPolicyManager:
    """
    old policy = 同一 base model + old LoRA 快照（CPU/offload）。
    - 不允许两份 base model 常驻 GPU
    - 通过在同一个 peft transformer 上 load/unload state dict 实现 old/new 切换
    """

    def __init__(self, *, update_interval: int, offload_to_cpu: bool = True):
        self.update_interval = int(update_interval)
        self.offload_to_cpu = bool(offload_to_cpu)
        self.snapshot: Optional[OldPolicySnapshot] = None

    def init_from_new(self, peft_transformer, *, step: int) -> None:
        sd = get_lora_state_dict(peft_transformer)
        if self.offload_to_cpu:
            sd = {k: v.detach().to("cpu") for k, v in sd.items()}
        self.snapshot = OldPolicySnapshot(step=int(step), lora_state=sd)

    def maybe_refresh(self, peft_transformer, *, step: int) -> bool:
        if self.snapshot is None:
            self.init_from_new(peft_transformer, step=step)
            return True
        if (int(step) - int(self.snapshot.step)) < int(self.update_interval):
            return False
        self.init_from_new(peft_transformer, step=step)
        return True

    def load_old_into(self, peft_transformer) -> None:
        if self.snapshot is None:
            raise RuntimeError("old policy snapshot is not initialized")
        set_lora_state_dict(peft_transformer, self.snapshot.lora_state)

    def save_to(self, path: Path) -> None:
        if self.snapshot is None:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"step": int(self.snapshot.step), "lora_state": self.snapshot.lora_state},
            str(path),
        )

    def load_from(self, path: Path) -> None:
        kwargs = {"map_location": "cpu"}
        try:
            if "weights_only" in inspect.signature(torch.load).parameters:
                kwargs["weights_only"] = False
        except Exception:
            pass
        obj = torch.load(str(path), **kwargs)
        self.snapshot = OldPolicySnapshot(step=int(obj["step"]), lora_state=obj["lora_state"])

