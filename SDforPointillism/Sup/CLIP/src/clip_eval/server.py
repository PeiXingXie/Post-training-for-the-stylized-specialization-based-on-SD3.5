from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .batching import AsyncPairBatcher
from .scorer import ClipScorer, PairItem, ScoreMode


class Pair(BaseModel):
    image_path: str = Field(..., description="本地图片路径（绝对/相对均可；服务端可配置 image_root 解析相对路径）")
    text: str = Field(..., description="文本描述")


class ScorePairsRequest(BaseModel):
    pairs: list[Pair]


class ScorePairsResponse(BaseModel):
    cosine_sim: list[float]
    clip_logit: list[float]
    logit_scale_exp: float


class ScoreRequest(BaseModel):
    image_paths: list[str]
    texts: list[str]
    mode: ScoreMode = "all_pairs"


class ScoreResponse(BaseModel):
    mode: Literal["all_pairs", "pairwise"]
    cosine_sim: Any
    clip_logit: Any
    logit_scale_exp: float


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def create_app(
    scorer: ClipScorer,
    *,
    max_batch_pairs: int = 256,
    max_wait_ms: int = 2,
    encode_batch_size: int = 64,
    image_root: str | None = None,
) -> FastAPI:
    app = FastAPI(title="CLIP Similarity Service", version="1.0")
    image_root_path = Path(image_root).expanduser().resolve() if image_root else None
    batcher = AsyncPairBatcher(
        scorer=scorer,
        max_batch_pairs=max_batch_pairs,
        max_wait_ms=max_wait_ms,
        encode_batch_size=encode_batch_size,
    )

    def _resolve_image_path(p: str) -> str:
        if not image_root_path:
            return p
        pp = Path(p)
        if pp.is_absolute():
            return str(pp)
        return str((image_root_path / pp).resolve())

    @app.on_event("startup")
    async def _startup():
        batcher.start()

    @app.on_event("shutdown")
    async def _shutdown():
        await batcher.close()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/clip/score_pairs", response_model=ScorePairsResponse)
    async def score_pairs(req: ScorePairsRequest):
        pairs = [PairItem(image_path=_resolve_image_path(p.image_path), text=p.text) for p in req.pairs]
        return await batcher.submit(pairs)

    @app.post("/v1/clip/score", response_model=ScoreResponse)
    async def score(req: ScoreRequest):
        result = await asyncio.to_thread(
            scorer.score_image_texts,
            [_resolve_image_path(p) for p in req.image_paths],
            req.texts,
            req.mode,
        )
        return {
            "mode": result["mode"],
            "cosine_sim": _jsonable(result["cosine_sim"]),
            "clip_logit": _jsonable(result["clip_logit"]),
            "logit_scale_exp": float(result.get("logit_scale_exp", 1.0)),
        }

    return app

