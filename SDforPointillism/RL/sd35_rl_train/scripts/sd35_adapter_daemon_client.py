from __future__ import annotations

"""
Client for sd35_adapter_daemon_server.py (JSON Lines over TCP).

Examples:
  python3 scripts/sd35_adapter_daemon_client.py --ping

  python3 scripts/sd35_adapter_daemon_client.py \
    --prompt "A capybara holding a sign that reads Hello World" \
    --out outputs/capybara.png

  python3 scripts/sd35_adapter_daemon_client.py \
    --set-adapter --adapter-path "/path/to/adapter_or_lora_state.pt"
"""

import argparse
import json
import socket
from typing import Any, Dict, Optional


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=6320)
    p.add_argument("--timeout", type=float, default=600.0)

    p.add_argument("--ping", action="store_true", help="Health check the daemon.")

    # generate
    p.add_argument("--prompt", type=str, required=False)
    p.add_argument("--negative_prompt", type=str, default=None)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=4.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--num_images_per_prompt", type=int, default=None)
    p.add_argument("--max_sequence_length", type=int, default=None)
    p.add_argument("--progress_every", type=int, default=None, help="Server-side progress log interval (steps).")
    p.add_argument("--out", type=str, required=False)

    # set adapter
    p.add_argument("--set-adapter", action="store_true", help="Send set_adapter command.")
    p.add_argument("--adapter-path", type=str, default="")
    p.add_argument("--adapter-type", type=str, default="auto", choices=["auto", "rl_lora_state", "peft_dir"])
    p.add_argument("--merge-and-unload", action="store_true", default=False)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--lora-target-modules", type=str, default="to_q,to_k,to_v,to_out.0")
    return p


def _send(host: str, port: int, timeout: float, payload: Dict[str, Any]) -> Dict[str, Any]:
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(data)
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
    if not buf:
        return {"ok": False, "error": "Empty response"}
    line = buf.split(b"\n", 1)[0]
    return json.loads(line.decode("utf-8"))


def main() -> int:
    args = build_argparser().parse_args()

    if args.ping:
        resp = _send(args.host, args.port, args.timeout, {"cmd": "ping"})
        print(json.dumps(resp, ensure_ascii=False))
        return 0 if resp.get("ok") else 2

    if args.set_adapter:
        payload: Dict[str, Any] = {
            "cmd": "set_adapter",
            "adapter_path": args.adapter_path,
            "adapter_type": args.adapter_type,
            "merge_and_unload": bool(args.merge_and_unload),
            "lora_r": int(args.lora_r),
            "lora_alpha": int(args.lora_alpha),
            "lora_dropout": float(args.lora_dropout),
            "lora_target_modules": str(args.lora_target_modules),
        }
        resp = _send(args.host, args.port, args.timeout, payload)
        print(json.dumps(resp, ensure_ascii=False))
        return 0 if resp.get("ok") else 2

    if not args.prompt or not args.out:
        raise SystemExit("Need --prompt and --out (or use --ping / --set-adapter).")

    payload = {
        "cmd": "generate",
        "prompt": args.prompt,
        "out": args.out,
        "steps": int(args.steps),
        "guidance": float(args.guidance),
    }
    if args.negative_prompt is not None:
        payload["negative_prompt"] = args.negative_prompt
    if args.seed is not None:
        payload["seed"] = int(args.seed)
    for k in ("height", "width", "num_images_per_prompt", "max_sequence_length"):
        v = getattr(args, k, None)
        if v is not None:
            payload[k] = int(v)
    if args.progress_every is not None:
        payload["progress_every"] = int(args.progress_every)

    resp = _send(args.host, args.port, args.timeout, payload)
    print(json.dumps(resp, ensure_ascii=False))
    return 0 if resp.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())

