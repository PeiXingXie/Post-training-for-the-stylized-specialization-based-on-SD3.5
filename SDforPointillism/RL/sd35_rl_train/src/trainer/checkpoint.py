from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import inspect

from ..config import TrainConfig
from ..utils.io import atomic_write_text
from ..utils.seed import get_rng_state, set_rng_state
from ..models.old_policy import OldPolicyManager
from ..models.lora import get_lora_state_dict, set_lora_state_dict
import yaml
import shutil


@dataclass(frozen=True)
class TrainState:
    step: int
    epoch: int
    data_cursor: int
    best_mean_total_reward: float
    best_checkpoint: str


def ckpt_dir(output_dir: Path, step: int) -> Path:
    return Path(output_dir) / "checkpoints" / f"step_{int(step):06d}"


def prune_checkpoints(output_dir: Path, *, keep: int) -> None:
    k = max(0, int(keep))
    root = Path(output_dir) / "checkpoints"
    if not root.exists() or k <= 0:
        return
    dirs = sorted([p for p in root.glob("step_*") if p.is_dir()])
    if len(dirs) <= k:
        return
    to_del = dirs[: len(dirs) - k]
    for d in to_del:
        shutil.rmtree(d, ignore_errors=True)

def save_checkpoint(
    cfg: TrainConfig,
    *,
    step: int,
    epoch: int,
    data_cursor: int,
    policy,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    old_policy: OldPolicyManager,
    best_mean_total_reward: float,
    best_checkpoint: str,
) -> Path:
    d = ckpt_dir(cfg.output_path, step)
    d.mkdir(parents=True, exist_ok=True)

    # 1) LoRA 权重（仅保存 LoRA state dict，避免依赖特定 adapter API）
    lora_sd = get_lora_state_dict(policy.peft_transformer)
    # Fail fast if PEFT weights are already corrupted. Saving NaNs will make eval generate black images.
    bad = 0
    total = 0
    for v in lora_sd.values():
        if not torch.is_tensor(v):
            continue
        x = v.detach()
        total += int(x.numel())
        try:
            bad += int((~torch.isfinite(x)).sum().item())
        except Exception:
            # Be conservative: if finiteness cannot be checked, treat as bad.
            bad += int(x.numel())
    if bad > 0:
        raise RuntimeError(
            f"Refuse to save checkpoint with non-finite PEFT weights: bad={bad} / total={total} (step={int(step)})"
        )
    # offload to cpu for portability
    lora_sd = {k: v.detach().to("cpu") for k, v in lora_sd.items()}
    torch.save(lora_sd, str(d / "lora_state.pt"))

    # 2) optimizer / scheduler
    torch.save(optimizer.state_dict(), str(d / "optimizer.pt"))
    if scheduler is not None:
        torch.save(scheduler.state_dict(), str(d / "scheduler.pt"))

    # 3) old policy snapshot
    old_policy.save_to(d / "old_policy.pt")

    # 4) rng states
    torch.save(get_rng_state(), str(d / "rng_state.pt"))

    # 5) config snapshot（YAML）
    (d / "config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # 6) train state
    st = TrainState(
        step=int(step),
        epoch=int(epoch),
        data_cursor=int(data_cursor),
        best_mean_total_reward=float(best_mean_total_reward),
        best_checkpoint=str(best_checkpoint),
    )
    atomic_write_text(d / "train_state.json", json.dumps(st.__dict__, ensure_ascii=False, indent=2))
    return d


def load_checkpoint(
    cfg: TrainConfig,
    *,
    checkpoint_path: Path,
    policy,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    old_policy: OldPolicyManager,
) -> TrainState:
    d = Path(checkpoint_path).expanduser().resolve()
    if not d.exists():
        raise FileNotFoundError(f"checkpoint_path not found: {d}")

    # load lora
    lora_p = d / "lora_state.pt"
    if not lora_p.exists():
        raise FileNotFoundError(f"missing lora_state.pt: {lora_p}")
    lora_sd = torch.load(str(lora_p), map_location="cpu")
    set_lora_state_dict(policy.peft_transformer, lora_sd)

    # optimizer
    opt_p = d / "optimizer.pt"
    if opt_p.exists():
        optimizer.load_state_dict(torch.load(str(opt_p), map_location="cpu"))

    sch_p = d / "scheduler.pt"
    if scheduler is not None and sch_p.exists():
        scheduler.load_state_dict(torch.load(str(sch_p), map_location="cpu"))

    # old policy
    old_p = d / "old_policy.pt"
    if old_p.exists():
        old_policy.load_from(old_p)

    rng_p = d / "rng_state.pt"
    if rng_p.exists():
        # PyTorch 2.6 changed `torch.load` default `weights_only` to True, which rejects
        # pickled Python/numpy objects used by RNG states. This checkpoint is local and trusted.
        # Prefer explicit weights_only=False when supported.
        kwargs = {"map_location": "cpu"}
        try:
            if "weights_only" in inspect.signature(torch.load).parameters:
                kwargs["weights_only"] = False
        except Exception:
            pass
        set_rng_state(torch.load(str(rng_p), **kwargs))

    state_json = json.loads((d / "train_state.json").read_text(encoding="utf-8"))
    return TrainState(
        step=int(state_json["step"]),
        epoch=int(state_json["epoch"]),
        data_cursor=int(state_json["data_cursor"]),
        best_mean_total_reward=float(state_json.get("best_mean_total_reward", -1e9)),
        best_checkpoint=str(state_json.get("best_checkpoint", "")),
    )

