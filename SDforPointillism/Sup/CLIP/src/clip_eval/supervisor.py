from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChildSpec:
    gpu: str
    port: int
    pid_file: str
    log_file: str
    args: list[str]


def _parse_gpus(gpus: str) -> list[str]:
    parts = [p.strip() for p in gpus.split(",")]
    return [p for p in parts if p]


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CLIP service supervisor (multi-GPU, GPU-resident).")

    p.add_argument("--gpus", default="0", help='GPU 列表，例如 "0,1,2"（每张卡启动一个进程）')
    p.add_argument("--base-port", type=int, default=18080, help="第一个实例端口，其后按 GPU 顺序递增")
    p.add_argument("--host", default="0.0.0.0")

    # model / scorer args (pass-through to clip_eval.serve)
    p.add_argument("--model-name", default="ViT-B-32")
    p.add_argument("--pretrained", default="laion2b_s34b_b79k")
    p.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--max-batch-pairs", type=int, default=256)
    p.add_argument("--max-wait-ms", type=int, default=2)
    p.add_argument("--encode-batch-size", type=int, default=64)
    p.add_argument("--image-root", default=None)
    p.add_argument("--log-level", default="info")

    # supervisor paths
    p.add_argument("--run-dir", default="run")
    p.add_argument("--logs-dir", default="logs/clip")
    p.add_argument("--effective-config", default="run/effective_config.json")

    p.add_argument(
        "--restart-on-exit",
        action="store_true",
        help="子进程异常退出时自动重启（默认关闭；更可控）",
    )
    p.add_argument("--restart-backoff-sec", type=float, default=2.0)
    return p


def _write_text(path: Path, s: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(s, encoding="utf-8")


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except Exception:
        return


def _spawn_child(
    *,
    root_dir: Path,
    gpu: str,
    port: int,
    host: str,
    serve_args: list[str],
    pid_file: Path,
    log_file: Path,
) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu

    root_src = str((root_dir / "src").resolve())
    existing_pp = env.get("PYTHONPATH", "")
    if existing_pp:
        if root_src not in existing_pp.split(":"):
            env["PYTHONPATH"] = f"{root_src}:{existing_pp}"
    else:
        env["PYTHONPATH"] = root_src

    cmd = [
        sys.executable,
        "-m",
        "clip_eval.serve",
        "--host",
        host,
        "--port",
        str(port),
        "--device",
        "cuda:0",
        *serve_args,
    ]

    log_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)

    with open(log_file, "ab", buffering=0) as f:
        # start_new_session: detach child process group from supervisor (更接近“守护”效果)
        proc = subprocess.Popen(
            cmd,
            cwd=str(root_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    _write_text(pid_file, str(proc.pid))
    return proc


def main() -> None:
    args = build_argparser().parse_args()

    root_dir = Path(__file__).resolve().parents[2]  # .../CLIP
    run_dir = (root_dir / args.run_dir).resolve()
    logs_dir = (root_dir / args.logs_dir).resolve()
    effective_cfg_path = (root_dir / args.effective_config).resolve()

    gpus = _parse_gpus(args.gpus)
    if not gpus:
        raise SystemExit("--gpus is empty")

    ts = time.strftime("%Y%m%d_%H%M%S")

    # build pass-through args for clip_eval.serve
    serve_args = [
        "--model-name",
        args.model_name,
        "--pretrained",
        args.pretrained,
        "--precision",
        args.precision,
        "--max-batch-pairs",
        str(args.max_batch_pairs),
        "--max-wait-ms",
        str(args.max_wait_ms),
        "--encode-batch-size",
        str(args.encode_batch_size),
        "--log-level",
        args.log_level,
    ]
    if args.image_root:
        serve_args.extend(["--image-root", args.image_root])

    children: dict[str, subprocess.Popen] = {}
    specs: dict[str, ChildSpec] = {}
    stopping = False

    def stop_all(sig: int | None = None) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True

        procs = list(children.items())
        for name, p in procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass

        deadline = time.time() + 30
        while time.time() < deadline:
            if all(p.poll() is not None for _, p in procs):
                break
            time.sleep(0.2)

        for name, p in procs:
            try:
                if p.poll() is None:
                    p.kill()
            except Exception:
                pass

    signal.signal(signal.SIGTERM, lambda *_: stop_all(signal.SIGTERM))
    signal.signal(signal.SIGINT, lambda *_: stop_all(signal.SIGINT))

    for idx, gpu in enumerate(gpus):
        port = int(args.base_port) + idx
        pid_file = run_dir / f"clip_gpu{gpu}_port{port}.pid"
        log_file = logs_dir / f"clip_gpu{gpu}_port{port}_{ts}.log"
        key = f"gpu{gpu}_port{port}"

        # stale pid file cleanup (do not trust it)
        if pid_file.exists():
            try:
                old_pid = pid_file.read_text(encoding="utf-8").strip()
            except Exception:
                old_pid = ""
            if old_pid.isdigit():
                try:
                    os.kill(int(old_pid), 0)
                    raise SystemExit(f"clip server seems already running: {pid_file} pid={old_pid}")
                except ProcessLookupError:
                    _safe_unlink(pid_file)
                except PermissionError:
                    raise
                except Exception:
                    _safe_unlink(pid_file)
            else:
                _safe_unlink(pid_file)

        proc = _spawn_child(
            root_dir=root_dir,
            gpu=gpu,
            port=port,
            host=args.host,
            serve_args=serve_args,
            pid_file=pid_file,
            log_file=log_file,
        )
        children[key] = proc
        specs[key] = ChildSpec(
            gpu=gpu,
            port=port,
            pid_file=str(pid_file.relative_to(root_dir)),
            log_file=str(log_file.relative_to(root_dir)),
            args=serve_args,
        )

        # write per-child json config snapshot (便于 status/排查)
        child_json = run_dir / f"clip_gpu{gpu}_port{port}.json"
        _write_text(child_json, json.dumps(asdict(specs[key]), ensure_ascii=False, indent=2))

    effective = {
        "supervisor": {
            "pid": os.getpid(),
            "ts": ts,
            "root_dir": str(root_dir),
            "run_dir": str(run_dir.relative_to(root_dir)),
            "logs_dir": str(logs_dir.relative_to(root_dir)),
            "restart_on_exit": bool(args.restart_on_exit),
            "restart_backoff_sec": float(args.restart_backoff_sec),
        },
        "serve": {
            "host": args.host,
            "base_port": int(args.base_port),
            "gpus": gpus,
            "model_name": args.model_name,
            "pretrained": args.pretrained,
            "precision": args.precision,
            "max_batch_pairs": int(args.max_batch_pairs),
            "max_wait_ms": int(args.max_wait_ms),
            "encode_batch_size": int(args.encode_batch_size),
            "image_root": args.image_root,
            "log_level": args.log_level,
        },
        "children": {k: asdict(v) for k, v in specs.items()},
    }
    _write_text(effective_cfg_path, json.dumps(effective, ensure_ascii=False, indent=2))

    # main loop: keep supervisor alive
    try:
        while not stopping:
            exited: list[str] = []
            for name, p in list(children.items()):
                rc = p.poll()
                if rc is not None:
                    exited.append(name)

            if exited and args.restart_on_exit and not stopping:
                for name in exited:
                    spec = specs[name]
                    time.sleep(max(0.0, float(args.restart_backoff_sec)))
                    proc = _spawn_child(
                        root_dir=root_dir,
                        gpu=spec.gpu,
                        port=spec.port,
                        host=args.host,
                        serve_args=spec.args,
                        pid_file=(root_dir / spec.pid_file),
                        log_file=(root_dir / spec.log_file),
                    )
                    children[name] = proc
            elif exited:
                # default: any child exit => stop all (fail-fast)
                stop_all()
                break

            time.sleep(0.5)
    finally:
        stop_all()


if __name__ == "__main__":
    main()

