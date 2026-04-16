from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class EvalSummary:
    mean_slot: Optional[float]
    mean_clip: Optional[float]
    mean_style: Optional[float]
    mean_artifact: Optional[float]
    mean_total_reward: Optional[float]
    invalid_count: int
    invalid_ratio: float


def _mean(xs: List[float]) -> Optional[float]:
    if not xs:
        return None
    return float(np.asarray(xs, dtype=np.float64).mean())


def summarize_rewards(
    *,
    slots: List[float],
    clips: List[float],
    styles: List[float],
    artifacts: List[float],
    totals: List[float],
    invalid_count: int,
    total_count: int,
) -> EvalSummary:
    inv_ratio = float(invalid_count) / float(max(1, int(total_count)))
    return EvalSummary(
        mean_slot=_mean(slots),
        mean_clip=_mean(clips),
        mean_style=_mean(styles),
        mean_artifact=_mean(artifacts),
        mean_total_reward=_mean(totals),
        invalid_count=int(invalid_count),
        invalid_ratio=float(inv_ratio),
    )

