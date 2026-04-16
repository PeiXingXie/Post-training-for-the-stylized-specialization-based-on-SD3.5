from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AdvantageResult:
    advantages: List[Optional[float]]  # aligned with input rewards; invalid -> None
    valid_count: int
    mean_reward: Optional[float]
    std_reward: Optional[float]
    skipped: bool
    reason: str


def group_normalize_advantages(total_rewards: List[Optional[float]], *, eps: float = 1e-6) -> AdvantageResult:
    """
    按任务书：仅使用有效样本做组内标准化。
    - 若有效样本数 < 2：跳过训练更新
    - std=0 时：adv=0
    """
    idx_valid = [i for i, r in enumerate(total_rewards) if r is not None]
    if len(idx_valid) < 2:
        return AdvantageResult(
            advantages=[None for _ in total_rewards],
            valid_count=len(idx_valid),
            mean_reward=None,
            std_reward=None,
            skipped=True,
            reason="valid<2",
        )
    vals = np.asarray([float(total_rewards[i]) for i in idx_valid], dtype=np.float64)
    mu = float(vals.mean())
    std = float(vals.std())
    advs: List[Optional[float]] = [None for _ in total_rewards]
    if std < float(eps):
        for i in idx_valid:
            advs[i] = 0.0
        return AdvantageResult(
            advantages=advs,
            valid_count=len(idx_valid),
            mean_reward=mu,
            std_reward=std,
            skipped=False,
            reason="std~0",
        )
    for i in idx_valid:
        advs[i] = float((float(total_rewards[i]) - mu) / (std + float(eps)))
    return AdvantageResult(
        advantages=advs,
        valid_count=len(idx_valid),
        mean_reward=mu,
        std_reward=std,
        skipped=False,
        reason="ok",
    )

