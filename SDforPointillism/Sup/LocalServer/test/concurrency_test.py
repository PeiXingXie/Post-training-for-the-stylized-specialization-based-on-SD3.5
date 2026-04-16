from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx


@dataclass
class Result:
    ok: bool
    status: int
    latency_ms: int
    error: str = ""


def _p(ms: List[int], q: float) -> int:
    if not ms:
        return -1
    ms_sorted = sorted(ms)
    idx = int(round((len(ms_sorted) - 1) * q))
    return int(ms_sorted[max(0, min(len(ms_sorted) - 1, idx))])


def load_text_requests(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def build_mm_request(template_path: Path, image_path: Path, *, model: str) -> Dict[str, Any]:
    tpl = json.loads(template_path.read_text(encoding="utf-8"))
    # 注入 model（便于 CLI 覆盖）
    tpl["model"] = model

    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    url = "data:image/jpeg;base64," + b64

    # 找到 __FILL_BY_SCRIPT__ 位置并替换
    messages = tpl.get("messages") or []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image_url":
                    iu = part.get("image_url") or {}
                    if iu.get("url") == "__FILL_BY_SCRIPT__":
                        iu["url"] = url
                        part["image_url"] = iu
    return tpl


async def one_call(
    client: httpx.AsyncClient,
    url: str,
    payload: Dict[str, Any],
    sem: asyncio.Semaphore,
) -> Result:
    t0 = time.time()
    async with sem:
        try:
            r = await client.post(url, json=payload)
            latency_ms = int((time.time() - t0) * 1000)
            if r.status_code != 200:
                return Result(False, r.status_code, latency_ms, error=r.text[:300])
            # 尝试解析，保证是真 JSON
            _ = r.json()
            return Result(True, r.status_code, latency_ms)
        except Exception as e:
            latency_ms = int((time.time() - t0) * 1000)
            return Result(False, 0, latency_ms, error=repr(e))


async def run(
    base_url: str,
    payloads: List[Dict[str, Any]],
    *,
    concurrency: int,
    total_requests: int,
    timeout_sec: float,
) -> List[Result]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    limits = httpx.Limits(max_connections=10_000, max_keepalive_connections=1_000)
    async with httpx.AsyncClient(timeout=timeout_sec, limits=limits) as client:
        tasks = []
        for i in range(int(total_requests)):
            payload = payloads[i % len(payloads)]
            tasks.append(asyncio.create_task(one_call(client, url, payload, sem)))
        return await asyncio.gather(*tasks)


def main() -> int:
    p = argparse.ArgumentParser(description="LocalServer concurrency test for /v1/chat/completions")
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:9000")
    p.add_argument("--model", type=str, default="Qwen3-VL-8B-Instruct")
    p.add_argument("--mode", type=str, choices=["text", "mm", "both"], default="text")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--timeout-sec", type=float, default=600.0)
    p.add_argument("--image", type=str, default="test/arkhip-kuindzhi_winter-2_resize1024.jpg")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    test_dir = Path(__file__).resolve().parent

    text_path = test_dir / "requests_text.jsonl"
    mm_tpl_path = test_dir / "requests_mm.template.json"
    image_path = (root / args.image).resolve() if not Path(args.image).is_absolute() else Path(args.image)

    payloads: List[Dict[str, Any]] = []

    if args.mode in ("text", "both"):
        text_payloads = load_text_requests(text_path)
        for x in text_payloads:
            x = dict(x)
            x["model"] = args.model
            payloads.append(x)

    if args.mode in ("mm", "both"):
        payloads.append(build_mm_request(mm_tpl_path, image_path, model=args.model))

    if not payloads:
        raise SystemExit("no payloads built")

    t0 = time.time()
    results = asyncio.run(
        run(
            args.base_url,
            payloads,
            concurrency=args.concurrency,
            total_requests=args.requests,
            timeout_sec=args.timeout_sec,
        )
    )
    elapsed_s = time.time() - t0

    oks = [r for r in results if r.ok]
    fails = [r for r in results if not r.ok]
    lat_ok = [r.latency_ms for r in oks]

    summary = {
        "base_url": args.base_url,
        "mode": args.mode,
        "model": args.model,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "ok": len(oks),
        "fail": len(fails),
        "elapsed_s": round(elapsed_s, 3),
        "qps": round((len(results) / elapsed_s) if elapsed_s > 0 else 0.0, 3),
        "latency_ms": {
            "min": min(lat_ok) if lat_ok else -1,
            "p50": _p(lat_ok, 0.50),
            "p90": _p(lat_ok, 0.90),
            "p99": _p(lat_ok, 0.99),
            "max": max(lat_ok) if lat_ok else -1,
            "avg": int(statistics.mean(lat_ok)) if lat_ok else -1,
        },
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if fails:
        print("\n--- first 5 failures ---")
        for r in fails[:5]:
            print(json.dumps({"status": r.status, "latency_ms": r.latency_ms, "error": r.error}, ensure_ascii=False))
    return 0 if not fails else 2


if __name__ == "__main__":
    raise SystemExit(main())

