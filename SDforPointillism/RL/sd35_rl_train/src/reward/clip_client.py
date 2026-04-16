from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional, Tuple

import requests

from ..utils.retry import RetryConfig, with_retry
from .cache_store import SqliteCacheStore, build_cache_key
from .normalizer import cosine_to_01, clamp01


def _score_pairs_url(base: str) -> str:
    b = (base or "").strip().rstrip("/")
    if b.endswith("/v1/clip/score_pairs"):
        return b
    if b.endswith("/v1/clip/score"):
        return b[:-len("/v1/clip/score")] + "/v1/clip/score_pairs"
    # treat as base url like http://127.0.0.1:18080
    return b + "/v1/clip/score_pairs"


@dataclass
class ClipClient:
    endpoint: str
    timeout_sec: float
    retry: RetryConfig
    cache: Optional[SqliteCacheStore] = None
    enable_cache: bool = True

    def score_clip_similarity(self, prompt: str, image_path: str) -> tuple[Optional[float], int, str]:
        """
        返回 (score_01_or_none, retry_count, err_str)
        """
        url = _score_pairs_url(self.endpoint)
        key = build_cache_key(kind="clip", endpoint=url, prompt=prompt, image_path=image_path)
        if self.enable_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return hit.value, 0, "" if hit.ok else hit.error

        def _call() -> float:
            payload = {"pairs": [{"image_path": image_path, "text": prompt}]}
            r = requests.post(url, json=payload, timeout=float(self.timeout_sec))
            r.raise_for_status()
            data = r.json()
            cos = data.get("cosine_sim")
            if not isinstance(cos, list) or not cos:
                raise ValueError(f"bad response cosine_sim: {cos}")
            return float(cos[0])

        val, retry_count, err = with_retry(_call, cfg=self.retry)
        if val is None:
            if self.enable_cache and self.cache is not None:
                self.cache.set(key, ok=False, value=None, error=err or "clip_failed")
            return None, int(retry_count), err or "clip_failed"

        score01 = cosine_to_01(float(val))
        if self.enable_cache and self.cache is not None:
            self.cache.set(key, ok=True, value=float(score01), error="")
        return float(score01), int(retry_count), ""

