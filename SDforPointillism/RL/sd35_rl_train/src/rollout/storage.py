from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class RolloutPaths:
    samples_root: Path
    train_samples_root: Path
    eval_samples_root: Path
    traj_root: Path


def build_rollout_paths(output_dir: Path) -> RolloutPaths:
    out = Path(output_dir)
    samples_root = out / "samples"
    return RolloutPaths(
        samples_root=samples_root,
        train_samples_root=samples_root / "train",
        eval_samples_root=samples_root / "eval",
        traj_root=out / "trajectories",
    )


def train_step_dir(paths: RolloutPaths, step: int) -> Path:
    d = paths.train_samples_root / f"step_{int(step):06d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def eval_step_dir(paths: RolloutPaths, step: int) -> Path:
    d = paths.eval_samples_root / f"step_{int(step):06d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def trajectory_dir(paths: RolloutPaths, step: int, *, split: str) -> Path:
    d = paths.traj_root / split / f"step_{int(step):06d}"
    d.mkdir(parents=True, exist_ok=True)
    return d

