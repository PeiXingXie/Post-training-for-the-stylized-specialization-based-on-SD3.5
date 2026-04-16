from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional, Sequence

from .scorer import ClipScorer, PairItem


@dataclass
class _WorkItem:
    pairs: list[PairItem]
    fut: asyncio.Future


class AsyncPairBatcher:
    """
    Request-level batching for (image_path, text) pairs.

    This keeps the model GPU-resident while allowing high concurrency:
    - HTTP layer stays async
    - GPU compute runs in a background worker that batches pairs across requests
    """

    def __init__(
        self,
        scorer: ClipScorer,
        max_batch_pairs: int = 256,
        max_wait_ms: int = 2,
        encode_batch_size: int = 64,
    ) -> None:
        self.scorer = scorer
        self.max_batch_pairs = int(max_batch_pairs)
        self.max_wait_ms = int(max_wait_ms)
        self.encode_batch_size = int(encode_batch_size)

        # Avoid relying on asyncio.Queue generics for older Python versions.
        self._q: asyncio.Queue = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run_loop())

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def submit(self, pairs: Sequence[PairItem]) -> dict:
        if self._task is None:
            self.start()

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        await self._q.put(_WorkItem(pairs=list(pairs), fut=fut))
        return await fut

    async def _run_loop(self) -> None:
        while True:
            first = await self._q.get()
            items = [first]
            total_pairs = len(first.pairs)

            deadline = asyncio.get_running_loop().time() + (self.max_wait_ms / 1000.0)
            while total_pairs < self.max_batch_pairs:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._q.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    break
                items.append(nxt)
                total_pairs += len(nxt.pairs)
                if total_pairs >= self.max_batch_pairs:
                    break

            flat_pairs: list[PairItem] = []
            spans: list[tuple[int, int]] = []
            cur = 0
            for it in items:
                flat_pairs.extend(it.pairs)
                spans.append((cur, cur + len(it.pairs)))
                cur += len(it.pairs)

            try:
                result = await asyncio.to_thread(
                    self.scorer.score_pairs,
                    flat_pairs,
                    self.encode_batch_size,
                )
                cosine = result["cosine_sim"]
                clip_logit = result["clip_logit"]
                logit_scale_exp = float(result.get("logit_scale_exp", 1.0))

                for it, (s, e) in zip(items, spans):
                    it.fut.set_result(
                        {
                            "cosine_sim": cosine[s:e].tolist(),
                            "clip_logit": clip_logit[s:e].tolist(),
                            "logit_scale_exp": logit_scale_exp,
                        }
                    )
            except Exception as ex:
                for it in items:
                    if not it.fut.done():
                        it.fut.set_exception(ex)

