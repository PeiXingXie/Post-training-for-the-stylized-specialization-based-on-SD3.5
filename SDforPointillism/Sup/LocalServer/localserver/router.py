from __future__ import annotations

import asyncio
import itertools
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse

from .task_prompting import apply_task_prompts

@dataclass
class Backend:
    base_url: str
    sem: asyncio.Semaphore
    healthy: bool = True
    last_error: str = ""
    last_checked_at: float = 0.0


class BackendPool:
    def __init__(
        self,
        base_urls: List[str],
        *,
        max_inflight_per_backend: int,
        request_timeout_sec: float,
    ) -> None:
        self.backends = [
            Backend(base_url=u.rstrip("/"), sem=asyncio.Semaphore(max(1, int(max_inflight_per_backend))))
            for u in base_urls
        ]
        self._rr = itertools.count(0)
        self._lock = asyncio.Lock()
        self._timeout = float(request_timeout_sec)
        self._client: Optional[httpx.AsyncClient] = None

    async def astart(self) -> None:
        if self._client is None:
            limits = httpx.Limits(max_connections=10_000, max_keepalive_connections=1_000)
            self._client = httpx.AsyncClient(timeout=self._timeout, limits=limits)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def snapshot(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for b in self.backends:
            out.append(
                {
                    "base_url": b.base_url,
                    "healthy": bool(b.healthy),
                    "last_error": b.last_error,
                    "last_checked_at": b.last_checked_at,
                }
            )
        return out

    async def health_check_once(self, b: Backend) -> None:
        assert self._client is not None
        url = f"{b.base_url}/v1/models"
        t0 = time.time()
        try:
            r = await self._client.get(url)
            ok = r.status_code == 200
            b.healthy = ok
            b.last_error = "" if ok else f"status={r.status_code}"
        except Exception as e:
            b.healthy = False
            b.last_error = repr(e)
        finally:
            b.last_checked_at = t0

    async def health_check_all(self) -> None:
        if self._client is None:
            await self.astart()
        assert self._client is not None
        await asyncio.gather(*(self.health_check_once(b) for b in self.backends))

    async def _choose_backend(self) -> Backend:
        async with self._lock:
            start = next(self._rr)
            n = len(self.backends)
            # 优先选 healthy；若全不健康，退化为轮询任意后端（便于快速恢复）
            for i in range(n):
                b = self.backends[(start + i) % n]
                if b.healthy:
                    return b
            return self.backends[start % n]

    async def proxy_json(
        self,
        path: str,
        payload: Dict[str, Any],
        *,
        headers: Dict[str, str],
        max_retries: int = 2,
    ) -> Tuple[int, Any]:
        if self._client is None:
            await self.astart()
        assert self._client is not None

        last_exc: Optional[Exception] = None
        for _ in range(max(0, int(max_retries)) + 1):
            b = await self._choose_backend()
            url = f"{b.base_url}{path}"
            async with b.sem:
                try:
                    r = await self._client.post(url, json=payload, headers=headers)
                    if r.status_code >= 500:
                        b.healthy = False
                        b.last_error = f"status={r.status_code}"
                        continue
                    return r.status_code, r.json()
                except Exception as e:
                    last_exc = e
                    b.healthy = False
                    b.last_error = repr(e)
                    continue
        raise RuntimeError(f"all backends failed, last={repr(last_exc)}")

    async def proxy_raw(
        self,
        method: str,
        path: str,
        *,
        content: bytes,
        headers: Dict[str, str],
        max_retries: int = 2,
    ) -> Response:
        if self._client is None:
            await self.astart()
        assert self._client is not None

        last_exc: Optional[Exception] = None
        for _ in range(max(0, int(max_retries)) + 1):
            b = await self._choose_backend()
            url = f"{b.base_url}{path}"
            async with b.sem:
                try:
                    async with self._client.stream(method, url, content=content, headers=headers) as r:
                        if r.status_code >= 500:
                            b.healthy = False
                            b.last_error = f"status={r.status_code}"
                            continue
                        ct = r.headers.get("content-type") or "application/octet-stream"
                        if "text/event-stream" in ct:
                            async def gen():
                                async for chunk in r.aiter_bytes():
                                    yield chunk
                            return StreamingResponse(gen(), status_code=r.status_code, media_type=ct)
                        data = await r.aread()
                        return Response(content=data, status_code=r.status_code, media_type=ct)
                except Exception as e:
                    last_exc = e
                    b.healthy = False
                    b.last_error = repr(e)
                    continue
        return JSONResponse(status_code=502, content={"error": "all backends failed", "last": repr(last_exc)})


def create_app(pool: BackendPool) -> FastAPI:
    app = FastAPI(title="LocalServer Router", version="0.1.0")

    @app.on_event("startup")
    async def _startup() -> None:
        await pool.astart()
        await pool.health_check_all()

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        await pool.aclose()

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        await pool.health_check_all()
        return {"backends": pool.snapshot()}

    @app.get("/v1/models")
    async def models() -> Response:
        # vLLM 的 /v1/models 一般是轻量接口：直接透传 GET
        return await pool.proxy_raw("GET", "/v1/models", content=b"", headers={}, max_retries=1)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> Response:
        body = await request.body()
        headers: Dict[str, str] = {}
        if authorization:
            headers["authorization"] = authorization
        ct = request.headers.get("content-type")
        if ct:
            headers["content-type"] = ct
        accept = request.headers.get("accept")
        if accept:
            headers["accept"] = accept
        # Optional task prompting: if payload contains a recognized task, inject system/user prompts
        # and strip custom fields before forwarding to vLLM/OpenAI-compatible backend.
        try:
            if ct and "json" in ct.lower():
                obj = json.loads(body.decode("utf-8", errors="replace"))
                if isinstance(obj, dict):
                    new_obj = apply_task_prompts(obj)
                    if new_obj is not obj:
                        body = json.dumps(new_obj, ensure_ascii=False).encode("utf-8")
        except Exception:
            # Best-effort only: never block proxying due to prompt-injection failure.
            pass

        return await pool.proxy_raw("POST", "/v1/chat/completions", content=body, headers=headers, max_retries=2)

    # 兜底：允许透传其他 /v1/* 接口（例如 embeddings / completions / responses 等）
    @app.api_route("/v1/{rest_of_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy_any(rest_of_path: str, request: Request, authorization: Optional[str] = Header(default=None)) -> Response:
        path = "/v1/" + rest_of_path
        content = await request.body()
        headers: Dict[str, str] = {}
        if authorization:
            headers["authorization"] = authorization
        ct = request.headers.get("content-type")
        if ct:
            headers["content-type"] = ct
        accept = request.headers.get("accept")
        if accept:
            headers["accept"] = accept
        return await pool.proxy_raw(request.method, path, content=content, headers=headers, max_retries=1)

    return app

