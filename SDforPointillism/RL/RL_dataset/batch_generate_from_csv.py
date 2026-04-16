from __future__ import annotations

import argparse
import csv
import hashlib
import json
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Batch generate samples from an arbitrary CSV via sd35 adapter daemon.")
    p.add_argument("--csv", type=str, required=True, help="CSV path. Must contain id_col and a prompt column.")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory for images.")
    p.add_argument(
        "--manifest",
        type=str,
        default="",
        help="Optional JSONL manifest output path (default: <out_dir>/manifest.jsonl).",
    )

    # columns / csv
    p.add_argument("--delimiter", type=str, default=",", help="CSV delimiter (default: ,).")
    p.add_argument("--id_col", type=str, default="id", help="ID column name used for output filename. Default: id")
    p.add_argument(
        "--prompt_col",
        type=str,
        default="",
        help="Prompt column name. If empty, auto-try: raw_caption, prompt, caption.",
    )

    # truncation
    p.add_argument("--start", type=int, default=0, help="Start row index (0-based, inclusive).")
    p.add_argument("--end", type=int, default=-1, help="End row index (0-based, exclusive). -1 means until end.")

    # daemon
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=6320)
    p.add_argument("--timeout_sec", type=float, default=600.0)
    p.add_argument("--server_progress_every", type=int, default=5, help="Server-side progress log interval (steps).")

    # generation
    p.add_argument("--negative_prompt", type=str, default=None)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=4.5)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--max_sequence_length", type=int, default=256)

    # seed control
    p.add_argument("--seed", type=int, default=None, help="Fixed seed for all samples (optional).")
    p.add_argument(
        "--seed_base",
        type=int,
        default=None,
        help="If set, derive per-id seed from (seed_base + hash(id)).",
    )

    # behavior
    p.add_argument("--overwrite", action="store_true", default=False, help="Overwrite existing images.")
    p.add_argument("--print_every", type=int, default=1, help="Print progress every N samples.")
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
    return json.loads(line.decode("utf-8", errors="replace"))


def _derive_seed(seed_base: int, sample_id: str) -> int:
    h = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()
    v = int(h[:8], 16)
    return int(seed_base) + int(v % (2**31 - 1))


def _read_csv(path: Path, *, delimiter: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=str(delimiter))
        for r in reader:
            rows.append(dict(r))
    return rows


def _pick_prompt_col(rows: List[Dict[str, Any]], preferred: str) -> str:
    if preferred:
        return preferred
    if not rows:
        return "raw_caption"
    keys = set(rows[0].keys())
    for k in ("raw_caption", "prompt", "caption"):
        if k in keys:
            return k
    # fallback: pick first non-id column
    for k in rows[0].keys():
        if k.lower() not in ("id", "prompt_id"):
            return k
    return "raw_caption"


def main() -> int:
    args = build_argparser().parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = (
        Path(args.manifest).expanduser().resolve() if str(args.manifest).strip() else (out_dir / "manifest.jsonl")
    )

    rows = _read_csv(csv_path, delimiter=args.delimiter)
    total = len(rows)
    start = max(0, int(args.start))
    end = int(args.end)
    if end < 0:
        end = total
    end = max(start, min(end, total))
    sub = rows[start:end]

    id_col = str(args.id_col)
    prompt_col = _pick_prompt_col(rows, str(args.prompt_col).strip())

    print(
        f"[batch] csv={csv_path} total_rows={total} slice=[{start},{end}) slice_count={len(sub)} "
        f"id_col={id_col} prompt_col={prompt_col} delimiter={args.delimiter!r}",
        flush=True,
    )
    print(f"[batch] out_dir={out_dir}", flush=True)
    print(f"[batch] daemon={args.host}:{args.port} timeout_sec={args.timeout_sec}", flush=True)

    ok_n = 0
    skip_n = 0
    fail_n = 0
    t0 = time.perf_counter()

    with manifest_path.open("a", encoding="utf-8") as mf:
        for j, r in enumerate(sub):
            i = start + j
            sample_id = str(r.get(id_col) or "").strip()
            if not sample_id:
                fail_n += 1
                mf.write(json.dumps({"row_index": i, "ok": False, "error": f"missing {id_col}"}, ensure_ascii=False) + "\n")
                continue

            prompt = str(r.get(prompt_col) or "").strip()
            if not prompt:
                fail_n += 1
                mf.write(
                    json.dumps(
                        {"row_index": i, "id": sample_id, "ok": False, "error": f"missing prompt_col={prompt_col}"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue

            out_path = out_dir / f"{sample_id}.png"
            if out_path.exists() and not bool(args.overwrite):
                skip_n += 1
                if int(args.print_every) > 0 and (j % int(args.print_every) == 0):
                    print(f"[{j+1}/{len(sub)}] SKIP id={sample_id} out={out_path}", flush=True)
                mf.write(
                    json.dumps(
                        {"row_index": i, "id": sample_id, "ok": True, "skipped": True, "out": str(out_path)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue

            seed = args.seed
            if seed is None and args.seed_base is not None:
                seed = _derive_seed(int(args.seed_base), sample_id)

            payload: Dict[str, Any] = {
                "cmd": "generate",
                "prompt": prompt,
                "out": str(out_path),
                "steps": int(args.steps),
                "guidance": float(args.guidance),
                "height": int(args.height),
                "width": int(args.width),
                "num_images_per_prompt": 1,  # daemon currently saves only the first image
                "max_sequence_length": int(args.max_sequence_length),
                "progress_every": int(args.server_progress_every),
            }
            if args.negative_prompt is not None:
                payload["negative_prompt"] = str(args.negative_prompt)
            if seed is not None:
                payload["seed"] = int(seed)

            t1 = time.perf_counter()
            resp = _send(args.host, int(args.port), float(args.timeout_sec), payload)
            dt = time.perf_counter() - t1

            if resp.get("ok"):
                ok_n += 1
                if int(args.print_every) > 0 and (j % int(args.print_every) == 0):
                    print(f"[{j+1}/{len(sub)}] OK   id={sample_id} dt={dt:.2f}s out={out_path}", flush=True)
                mf.write(
                    json.dumps(
                        {
                            "row_index": i,
                            "id": sample_id,
                            "ok": True,
                            "elapsed_sec": round(float(dt), 6),
                            "out": str(out_path),
                            "seed": seed,
                            "steps": int(args.steps),
                            "guidance": float(args.guidance),
                            "height": int(args.height),
                            "width": int(args.width),
                            "prompt": prompt,
                            "daemon": f"{args.host}:{args.port}",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            else:
                fail_n += 1
                err = str(resp.get("error", "unknown_error"))
                if int(args.print_every) > 0 and (j % int(args.print_every) == 0):
                    print(f"[{j+1}/{len(sub)}] FAIL id={sample_id} dt={dt:.2f}s err={err[:120]}", flush=True)
                mf.write(
                    json.dumps(
                        {
                            "row_index": i,
                            "id": sample_id,
                            "ok": False,
                            "elapsed_sec": round(float(dt), 6),
                            "error": err,
                            "out": str(out_path),
                            "seed": seed,
                            "prompt": prompt,
                            "daemon": f"{args.host}:{args.port}",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            mf.flush()

    total_dt = time.perf_counter() - t0
    print(
        f"[done] ok={ok_n} skip={skip_n} fail={fail_n} count={len(sub)} elapsed_sec={total_dt:.2f} manifest={manifest_path}",
        flush=True,
    )
    return 0 if fail_n == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

