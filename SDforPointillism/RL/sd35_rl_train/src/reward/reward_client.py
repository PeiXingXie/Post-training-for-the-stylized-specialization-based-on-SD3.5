from __future__ import annotations

import concurrent.futures as cf
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

from ..config import TrainConfig
from ..utils.retry import RetryConfig
from .aggregator import RewardResult, RewardWeights, aggregate
from .cache_store import SqliteCacheStore
from .clip_client import ClipClient
from .vlm_client import VLMJudgeClient


@dataclass
class RewardClients:
    vlm: VLMJudgeClient
    clip: ClipClient


@dataclass(frozen=True)
class RewardRequest:
    """
    One image reward request.
    - raw_caption: used for CLIP text and SlotCheck raw_caption
    - slot_dict: used for SlotCheck placeholder insertion
    """

    raw_caption: str
    image_path: str
    slot_dict: dict


def build_reward_clients(cfg: TrainConfig) -> tuple[RewardClients, Optional[SqliteCacheStore]]:
    cache: Optional[SqliteCacheStore] = None
    if bool(cfg.enable_reward_cache):
        cache = SqliteCacheStore(cfg.output_path / "reward_cache" / "reward_cache.sqlite3")

    retry = RetryConfig(
        timeout_sec=float(cfg.reward_timeout_sec),
        max_retry=int(cfg.reward_max_retry),
        backoff_sec=float(cfg.reward_retry_backoff_sec),
    )
    vlm = VLMJudgeClient(
        endpoint=cfg.vlm_endpoint,
        model=str(cfg.vlm_model),
        max_tokens=int(cfg.vlm_max_tokens),
        timeout_sec=float(cfg.reward_timeout_sec),
        retry=retry,
        cache=cache,
        enable_cache=bool(cfg.enable_reward_cache),
    )
    clip = ClipClient(
        endpoint=cfg.clip_endpoint,
        timeout_sec=float(cfg.reward_timeout_sec),
        retry=retry,
        cache=cache,
        enable_cache=bool(cfg.enable_reward_cache),
    )
    return RewardClients(vlm=vlm, clip=clip), cache


class RewardComputer:
    def __init__(self, clients: RewardClients, *, weights: RewardWeights, max_concurrency: int):
        self.clients = clients
        self.weights = weights
        self.max_concurrency = max(1, int(max_concurrency))
        # Reuse a single executor so callers can overlap reward with GPU work.
        self._executor: Optional[cf.ThreadPoolExecutor] = None

    def _score_one_serial(self, req: RewardRequest) -> RewardResult:
        """
        单样本四项 reward（串行）：
        - 任务书允许“单样本四项可串行或并行”
        - 并发从“跨样本”层面提供（score_many），避免嵌套线程池
        """
        raw = str(req.raw_caption)
        img = str(req.image_path)

        # 1) Slot reward (VLM SlotCheck + hard coding)
        slot, rs, es = self.clients.vlm.score_slot(raw_caption=raw, slot_dict=req.slot_dict, image_path=img)

        # 2) CLIP similarity -> [0,1]
        clip, rc, ec = self.clients.clip.score_clip_similarity(raw, img)

        # 3) Style reward + Artifact penalty (single VLM call)
        style, art, rsa, esa = self.clients.vlm.score_style_artifact(image_path=img)

        retry_sum = int(rs) + int(rsa) + int(rc)
        invalid_reason = ""
        if slot is None:
            invalid_reason = f"slot_failed:{es}"
        elif clip is None:
            invalid_reason = f"clip_failed:{ec}"
        elif style is None:
            invalid_reason = f"style_failed:{esa}"
        elif art is None:
            invalid_reason = f"artifact_failed:{esa}"

        return aggregate(
            slot=slot,
            clip=clip,
            style=style,
            artifact=art,
            weights=self.weights,
            retry_count=retry_sum,
            invalid_reason=invalid_reason,
        )

    def score_one(self, req: RewardRequest) -> RewardResult:
        return self._score_one_serial(req)

    def _get_executor(self) -> cf.ThreadPoolExecutor:
        if self._executor is None:
            self._executor = cf.ThreadPoolExecutor(max_workers=self.max_concurrency)
        return self._executor

    def submit_requests(self, reqs: Iterable[RewardRequest]) -> list[cf.Future[RewardResult]]:
        """
        Submit many reward requests to the shared threadpool.
        This enables overlap with rollout/training stages.
        """
        ex = self._get_executor()
        futs: list[cf.Future[RewardResult]] = []
        for r in reqs:
            futs.append(ex.submit(self._score_one_serial, r))
        return futs

    def score_requests(self, reqs: list[RewardRequest]) -> list[RewardResult]:
        """
        Blocking helper for many reward requests.
        Returns results in the same order as input.
        """
        if not reqs:
            return []
        futs = self.submit_requests(reqs)
        return [f.result() for f in futs]

    def score_many(self, prompt: str, image_paths: list[str]) -> list[RewardResult]:
        """
        跨样本并发打分（满足任务书“同一批样本可并发提交 reward 请求”）。
        并发度由 reward_max_concurrency 控制。
        """
        if not image_paths:
            return []
        # Backward compat: no slot_dict info -> SlotCheck will likely be invalid. Prefer score_requests().
        dummy = {"objects": [], "attributes": [], "counts": [], "relations": [], "scene_background": []}
        return self.score_requests([RewardRequest(raw_caption=str(prompt), image_path=p, slot_dict=dummy) for p in image_paths])

    def close(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=True, cancel_futures=False)
            except Exception:
                pass
            self._executor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

