from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class TrainHistoryRow:
    step: int
    epoch: int
    prompt_ids: Optional[List[str]]
    valid_sample_count: int
    invalid_sample_count: int
    mean_slot: Optional[float]
    mean_clip: Optional[float]
    mean_style: Optional[float]
    mean_artifact: Optional[float]
    mean_total_reward: Optional[float]
    mean_advantage: Optional[float]
    policy_loss: Optional[float]
    kl_loss: Optional[float]
    total_loss: Optional[float]
    # extra training dynamics (useful to judge whether policy is updating)
    mean_ratio: Optional[float]
    mean_abs_ratio_minus1: Optional[float]
    mean_logp_diff: Optional[float]
    mean_abs_logp_diff: Optional[float]
    lr: Optional[float]
    elapsed_sec: float
    retry_count: int

