from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from ..utils.io import JsonlWriter


@dataclass
class ManifestPaths:
    train_rollout_jsonl: Path
    eval_rollout_jsonl: Path


def default_manifest_paths(output_dir: Path) -> ManifestPaths:
    out = Path(output_dir)
    return ManifestPaths(
        train_rollout_jsonl=out / "manifests" / "train_rollout.jsonl",
        eval_rollout_jsonl=out / "manifests" / "eval_rollout.jsonl",
    )


class RolloutManifestWriter:
    """
    按任务书要求流式写入 rollout manifest（JSONL）。
    注意：更新 reward/advantage 时也以“追加新记录”方式写入，避免随机写带来的复杂性。
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._w = JsonlWriter(self.path)

    def write(self, record: Dict[str, Any]) -> None:
        self._w.write(record)

    def close(self) -> None:
        self._w.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def build_manifest_record(
    *,
    prompt_id: str,
    prompt: str,
    seed: int,
    image_path: str,
    slot: Optional[float],
    clip: Optional[float],
    style: Optional[float],
    artifact: Optional[float],
    total_reward: Optional[float],
    valid_sample: bool,
    invalid_reason: str,
    advantage: Optional[float],
    generation: Dict[str, Any],
    rollout_surrogate: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "prompt_id": str(prompt_id),
        "prompt": str(prompt),
        "seed": int(seed),
        "image_path": str(image_path),
        "slot": slot,
        "clip": clip,
        "style": style,
        "artifact": artifact,
        "total_reward": total_reward,
        "valid_sample": bool(valid_sample),
        "invalid_reason": str(invalid_reason or ""),
        "advantage": advantage,
        # generation metadata
        **generation,
        # surrogate metadata (复算 logprob / KL 所需)
        "rollout_surrogate": rollout_surrogate,
    }

