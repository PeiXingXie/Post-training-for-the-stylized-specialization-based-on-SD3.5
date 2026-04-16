from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn

from .router import BackendPool, create_app
from .utils import abs_path, deep_update, ensure_dir, load_yaml_or_json, parse_csv_ints, set_if_not_none, write_json
from .vllm_backend import BackendLaunchSpec, build_vllm_cmd, format_cmd, launch_vllm_backend


def _now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def wait_http_ready(base_url: str, timeout_sec: float = 20 * 60, interval_sec: float = 2.0) -> bool:
    import urllib.request

    deadline = time.time() + float(timeout_sec)
    url = base_url.rstrip("/") + "/v1/models"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                if getattr(r, "status", 0) == 200:
                    return True
        except Exception:
            pass
        time.sleep(float(interval_sec))
    return False


async def keepalive_loop(
    base_urls: List[str],
    *,
    model: str,
    interval_sec: float,
    concurrency: int,
    max_tokens: int,
    prompt: str,
) -> None:
    import httpx

    urls = [u.rstrip("/") + "/v1/chat/completions" for u in base_urls]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
    }
    limits = httpx.Limits(max_connections=10_000, max_keepalive_connections=1_000)
    async with httpx.AsyncClient(timeout=60.0, limits=limits) as client:
        while True:
            async def _once() -> None:
                try:
                    # 每个 tick：对每个 backend 打一组 keepalive（并发数可调）
                    # 这比只打某一个 backend 更符合“多 GPU 常态化占用”的诉求
                    await asyncio.gather(*(client.post(url, json=payload) for url in urls))
                except Exception:
                    return

            await asyncio.gather(*(_once() for _ in range(max(1, int(concurrency)))))
            await asyncio.sleep(max(0.1, float(interval_sec)))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LocalServer supervisor (vLLM backends + router)")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="config yaml/json path (relative to project root)")

    # 高优先级 CLI 覆盖（只要显式传入就覆盖 config）
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--served-model-name", type=str, default=None)
    p.add_argument("--gpus", type=str, default=None, help='comma-separated GPU ids, e.g. "0,1,2"')
    p.add_argument("--backend-host", type=str, default=None)
    p.add_argument("--backend-base-port", type=int, default=None)

    p.add_argument("--tensor-parallel-size", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=None)
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--max-num-batched-tokens", type=int, default=None)
    p.add_argument("--dtype", type=str, default=None)
    p.add_argument("--trust-remote-code", action="store_true", default=False)
    p.add_argument("--no-trust-remote-code", action="store_true", default=False)
    p.add_argument("--disable-log-requests", action="store_true", default=False)
    p.add_argument("--enable-log-requests", action="store_true", default=False)
    p.add_argument("--enforce-eager", action="store_true", default=False)
    p.add_argument("--no-enforce-eager", action="store_true", default=False)
    p.add_argument("--enable-flash-attn-shim", action="store_true", default=False)
    p.add_argument("--disable-flash-attn-shim", action="store_true", default=False)

    p.add_argument("--router-host", type=str, default=None)
    p.add_argument("--router-port", type=int, default=None)
    p.add_argument("--router-workers", type=int, default=None)
    p.add_argument("--router-request-timeout-sec", type=float, default=None)
    p.add_argument("--router-max-inflight-per-backend", type=int, default=None)

    p.add_argument("--keepalive-enabled", action="store_true", default=False)
    p.add_argument("--keepalive-disabled", action="store_true", default=False)
    p.add_argument("--keepalive-interval-sec", type=float, default=None)
    p.add_argument("--keepalive-concurrency", type=int, default=None)
    p.add_argument("--keepalive-max-tokens", type=int, default=None)
    p.add_argument("--keepalive-prompt", type=str, default=None)

    return p


def load_effective_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_yaml_or_json(abs_path(args.config))

    router: Dict[str, Any] = dict(cfg.get("router") or {})
    backends: Dict[str, Any] = dict(cfg.get("backends") or {})
    keepalive: Dict[str, Any] = dict(cfg.get("keepalive") or {})

    # backends 覆盖
    set_if_not_none(backends, "model", args.model)
    set_if_not_none(backends, "served_model_name", args.served_model_name)
    set_if_not_none(backends, "host", args.backend_host)
    set_if_not_none(backends, "base_port", args.backend_base_port)
    set_if_not_none(backends, "gpus", args.gpus)

    set_if_not_none(backends, "tensor_parallel_size", args.tensor_parallel_size)
    set_if_not_none(backends, "gpu_memory_utilization", args.gpu_memory_utilization)
    set_if_not_none(backends, "max_model_len", args.max_model_len)
    set_if_not_none(backends, "max_num_batched_tokens", args.max_num_batched_tokens)
    set_if_not_none(backends, "dtype", args.dtype)

    if args.trust_remote_code and args.no_trust_remote_code:
        raise SystemExit("conflict: --trust-remote-code and --no-trust-remote-code")
    if args.trust_remote_code:
        backends["trust_remote_code"] = True
    if args.no_trust_remote_code:
        backends["trust_remote_code"] = False

    if args.disable_log_requests and args.enable_log_requests:
        raise SystemExit("conflict: --disable-log-requests and --enable-log-requests")
    if args.disable_log_requests:
        backends["disable_log_requests"] = True
    if args.enable_log_requests:
        backends["disable_log_requests"] = False

    if args.enforce_eager and args.no_enforce_eager:
        raise SystemExit("conflict: --enforce-eager and --no-enforce-eager")
    if args.enforce_eager:
        backends["enforce_eager"] = True
    if args.no_enforce_eager:
        backends["enforce_eager"] = False

    if args.enable_flash_attn_shim and args.disable_flash_attn_shim:
        raise SystemExit("conflict: --enable-flash-attn-shim and --disable-flash-attn-shim")
    if args.enable_flash_attn_shim:
        backends["enable_flash_attn_shim"] = True
    if args.disable_flash_attn_shim:
        backends["enable_flash_attn_shim"] = False

    # router 覆盖
    set_if_not_none(router, "host", args.router_host)
    set_if_not_none(router, "port", args.router_port)
    set_if_not_none(router, "workers", args.router_workers)
    set_if_not_none(router, "request_timeout_sec", args.router_request_timeout_sec)
    set_if_not_none(router, "max_inflight_per_backend", args.router_max_inflight_per_backend)

    # keepalive 覆盖
    if args.keepalive_enabled and args.keepalive_disabled:
        raise SystemExit("conflict: --keepalive-enabled and --keepalive-disabled")
    if args.keepalive_enabled:
        keepalive["enabled"] = True
    if args.keepalive_disabled:
        keepalive["enabled"] = False
    set_if_not_none(keepalive, "interval_sec", args.keepalive_interval_sec)
    set_if_not_none(keepalive, "concurrency", args.keepalive_concurrency)
    set_if_not_none(keepalive, "max_tokens", args.keepalive_max_tokens)
    set_if_not_none(keepalive, "prompt", args.keepalive_prompt)

    out = {"router": router, "backends": backends, "keepalive": keepalive}
    return out


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_effective_config(args)

    import importlib.util
    if importlib.util.find_spec("vllm") is None:
        raise SystemExit("missing dependency: vllm (install it in your runtime env to launch backends)")

    root = abs_path(".")
    run_dir = ensure_dir(root / "run")
    logs_dir = ensure_dir(root / "logs")
    backends_log_dir = ensure_dir(logs_dir / "backends")

    write_json(run_dir / "effective_config.json", cfg)

    bcfg = cfg["backends"]
    gpus = parse_csv_ints(str(bcfg.get("gpus") or "0"))
    backend_host = str(bcfg.get("host") or "127.0.0.1")
    base_port = int(bcfg.get("base_port") or 8001)
    model = str(bcfg.get("model") or "")
    served_model_name = str(bcfg.get("served_model_name") or "served-model")

    if not model.strip():
        raise SystemExit("backends.model is required (use --model or configs/default.yaml)")

    specs: List[BackendLaunchSpec] = []
    for i, gpu_id in enumerate(gpus):
        specs.append(
            BackendLaunchSpec(
                host=backend_host,
                port=base_port + i,
                gpu_id=gpu_id,
                model=model,
                served_model_name=served_model_name,
                tensor_parallel_size=int(bcfg.get("tensor_parallel_size") or 1),
                gpu_memory_utilization=float(bcfg.get("gpu_memory_utilization") or 0.9),
                max_model_len=int(bcfg.get("max_model_len") or 32768),
                max_num_batched_tokens=int(bcfg.get("max_num_batched_tokens") or 8192),
                dtype=str(bcfg.get("dtype") or "bfloat16"),
                trust_remote_code=bool(bcfg.get("trust_remote_code", True)),
                disable_log_requests=bool(bcfg.get("disable_log_requests", True)),
                enforce_eager=bool(bcfg.get("enforce_eager", False)),
                enable_flash_attn_shim=bool(bcfg.get("enable_flash_attn_shim", False)),
                extra_args=list(bcfg.get("extra_args") or []) or None,
            )
        )

    procs = []
    backend_urls: List[str] = []
    for i, spec in enumerate(specs):
        log_file = backends_log_dir / f"vllm_gpu{spec.gpu_id}_port{spec.port}_{_now_ts()}.log"
        pid_file = run_dir / f"vllm_gpu{spec.gpu_id}_port{spec.port}.pid"
        cmd = build_vllm_cmd(spec)
        write_json(run_dir / f"vllm_gpu{spec.gpu_id}_port{spec.port}.json", {"spec": asdict(spec), "cmd": cmd, "cmd_str": format_cmd(cmd), "log": str(log_file)})
        proc = launch_vllm_backend(spec, log_file=log_file, pid_file=pid_file)
        procs.append(proc)
        backend_urls.append(f"http://{spec.host}:{spec.port}")
        print(f"[LocalServer] backend launched gpu={spec.gpu_id} url={backend_urls[-1]} log={log_file}", flush=True)

    rcfg = cfg["router"]
    router_host = str(rcfg.get("host") or "127.0.0.1")
    router_port = int(rcfg.get("port") or 9000)
    router_workers = int(rcfg.get("workers") or 1)
    request_timeout_sec = float(rcfg.get("request_timeout_sec") or 600)
    max_inflight_per_backend = int(rcfg.get("max_inflight_per_backend") or 128)

    pool = BackendPool(
        backend_urls,
        max_inflight_per_backend=max_inflight_per_backend,
        request_timeout_sec=request_timeout_sec,
    )
    app = create_app(pool)
    print(f"[LocalServer] router starting at http://{router_host}:{router_port} with {len(backend_urls)} backend(s)", flush=True)

    kcfg = cfg.get("keepalive") or {}
    keepalive_enabled = bool(kcfg.get("enabled", False))

    stop = asyncio.Event()

    def _terminate_children() -> None:
        for p in procs:
            try:
                if p.poll() is not None:
                    continue
                if os.name == "posix":
                    os.killpg(p.pid, signal.SIGTERM)
                else:
                    p.terminate()
            except Exception:
                pass

        deadline = time.time() + 30
        for p in procs:
            try:
                while p.poll() is None and time.time() < deadline:
                    time.sleep(0.2)
            except Exception:
                pass

        for p in procs:
            try:
                if p.poll() is None and os.name == "posix":
                    os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass

    def _handle_sig(_sig: int, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    config = uvicorn.Config(
        app,
        host=router_host,
        port=router_port,
        workers=router_workers,
        log_level="info",
    )
    server = uvicorn.Server(config)

    async def _serve() -> None:
        # 即使后端尚未 ready，也先启动路由，保证 /health 可用；后端 ready 后转发自然恢复。
        keepalive_task: Optional[asyncio.Task] = None
        if keepalive_enabled:
            keepalive_task = asyncio.create_task(
                keepalive_loop(
                    backend_urls,
                    model=served_model_name,
                    interval_sec=float(kcfg.get("interval_sec") or 2.0),
                    concurrency=int(kcfg.get("concurrency") or 8),
                    max_tokens=int(kcfg.get("max_tokens") or 32),
                    prompt=str(kcfg.get("prompt") or "ping"),
                )
            )
        try:
            await asyncio.gather(server.serve(), stop.wait())
        finally:
            if keepalive_task:
                keepalive_task.cancel()
            server.should_exit = True

    try:
        asyncio.run(_serve())
    finally:
        _terminate_children()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

