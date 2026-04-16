from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .normalizer import clamp01


@dataclass(frozen=True)
class RewardWeights:
    w_slot: float = 0.45
    w_clip: float = 0.20
    w_style: float = 0.20
    w_artifact: float = 0.15


@dataclass(frozen=True)
class RewardResult:
    slot: Optional[float]
    clip: Optional[float]
    style: Optional[float]
    artifact: Optional[float]
    total: Optional[float]
    valid_sample: bool
    invalid_reason: str
    retry_count: int


def aggregate(
    *,
    slot: Optional[float],
    clip: Optional[float],
    style: Optional[float],
    artifact: Optional[float],
    weights: RewardWeights,
    retry_count: int,
    invalid_reason: str,
) -> RewardResult:
    if slot is None or clip is None or style is None or artifact is None:
        return RewardResult(
            slot=slot,
            clip=clip,
            style=style,
            artifact=artifact,
            total=None,
            valid_sample=False,
            invalid_reason=str(invalid_reason or "reward_none"),
            retry_count=int(retry_count),
        )

    total = (
        float(weights.w_slot) * float(slot)
        + float(weights.w_clip) * float(clip)
        + float(weights.w_style) * float(style)
        - float(weights.w_artifact) * float(artifact)
    )
    # 子项保证 [0,1]，total 也裁剪到 [0,1] 便于统计（不会影响 advantage 的相对关系太多）
    total = clamp01(float(total))
    return RewardResult(
        slot=float(slot),
        clip=float(clip),
        style=float(style),
        artifact=float(artifact),
        total=float(total),
        valid_sample=True,
        invalid_reason="",
        retry_count=int(retry_count),
    )

