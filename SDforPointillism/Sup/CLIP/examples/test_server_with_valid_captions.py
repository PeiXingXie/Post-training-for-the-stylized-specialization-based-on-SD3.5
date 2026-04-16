from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class RowItem:
    idx: int
    row: Dict[str, str]
    image_path: str
    caption: str


def _is_nan_like(s: str) -> bool:
    x = (s or "").strip().lower()
    return x in {"", "nan", "none", "null"}


def _post_json(url: str, payload: dict, timeout_s: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _candidate_roots(csv_path: str) -> List[str]:
    csv_dir = os.path.dirname(os.path.abspath(csv_path))
    roots = [csv_dir]
    cur = csv_dir
    for _ in range(8):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        roots.append(parent)
        cur = parent

    # 基于脚本位置补充“项目内”的常见根目录（避免硬编码绝对路径）
    try:
        here = Path(__file__).resolve()
        clip_root = here.parents[1]  # .../Sup/CLIP
        sup_root = here.parents[2]   # .../Sup
        sd_root = here.parents[3]    # .../SDforPointillism
        for p in [clip_root, sup_root, sd_root, sd_root / "SFT", sd_root / "SFT" / "OFT_for_SD"]:
            if p.exists():
                roots.append(str(p))
    except Exception:
        pass

    # 去重保序
    seen = set()
    out = []
    for r in roots:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def _try_resolve(p: str, roots: List[str]) -> Optional[str]:
    if os.path.isabs(p):
        return p if os.path.isfile(p) else None
    for r in roots:
        cand = os.path.join(r, p)
        if os.path.isfile(cand):
            return cand
    return None


def _resolve_image_path(
    p: str,
    *,
    image_root: Optional[str],
    csv_path: str,
    exts: List[str],
) -> Optional[str]:
    if _is_nan_like(p):
        return None

    p = p.strip()
    roots: List[str] = []
    if image_root:
        roots.append(image_root)
    roots.extend(_candidate_roots(csv_path))

    hit = _try_resolve(p, roots)
    if hit:
        return hit

    # If user passes "id" (no extension), try common extensions.
    base, ext = os.path.splitext(p)
    if ext:
        return None

    for e in exts:
        e = e.strip()
        if not e:
            continue
        if not e.startswith("."):
            e = "." + e
        hit = _try_resolve(base + e, roots)
        if hit:
            return hit

    return None


def _read_items(
    csv_path: str,
    *,
    path_col: str,
    caption_col: str,
    image_root: Optional[str],
    limit: int,
    exts: List[str],
) -> Tuple[List[RowItem], List[Tuple[int, Dict[str, str]]]]:
    items: List[RowItem] = []
    missing: List[Tuple[int, Dict[str, str]]] = []

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError("CSV 似乎没有表头。")

        for i, row in enumerate(reader):
            if limit > 0 and len(items) >= limit:
                break

            img_raw = (row.get(path_col) or "").strip()
            cap = (row.get(caption_col) or "").strip()
            if _is_nan_like(cap):
                missing.append((i, row))
                continue

            img_abs = _resolve_image_path(img_raw, image_root=image_root, csv_path=csv_path, exts=exts)
            if not img_abs:
                missing.append((i, row))
                continue

            items.append(RowItem(idx=i, row=row, image_path=img_abs, caption=cap))

    return items, missing


def _chunks(xs: List[RowItem], n: int) -> Iterable[List[RowItem]]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _summary(arr: List[float]) -> Dict[str, float]:
    xs = [x for x in arr if not math.isnan(x) and math.isfinite(x)]
    if not xs:
        return {"count": 0.0, "mean": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "count": float(len(xs)),
        "mean": float(sum(xs) / len(xs)),
        "min": float(min(xs)),
        "max": float(max(xs)),
    }


def _percentile(sorted_xs: List[float], q: float) -> float:
    if not sorted_xs:
        return float("nan")
    if q <= 0:
        return float(sorted_xs[0])
    if q >= 1:
        return float(sorted_xs[-1])

    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_xs[lo])
    w = pos - lo
    return float(sorted_xs[lo] * (1.0 - w) + sorted_xs[hi] * w)


def _latency_report(seconds: List[float]) -> Dict[str, float]:
    xs = [x for x in seconds if x >= 0 and math.isfinite(x)]
    if not xs:
        return {
            "count": 0.0,
            "mean_ms": float("nan"),
            "p50_ms": float("nan"),
            "p90_ms": float("nan"),
            "p99_ms": float("nan"),
            "min_ms": float("nan"),
            "max_ms": float("nan"),
        }

    xs_sorted = sorted(xs)
    return {
        "count": float(len(xs_sorted)),
        "mean_ms": float(sum(xs_sorted) / len(xs_sorted) * 1000.0),
        "p50_ms": float(_percentile(xs_sorted, 0.50) * 1000.0),
        "p90_ms": float(_percentile(xs_sorted, 0.90) * 1000.0),
        "p99_ms": float(_percentile(xs_sorted, 0.99) * 1000.0),
        "min_ms": float(xs_sorted[0] * 1000.0),
        "max_ms": float(xs_sorted[-1] * 1000.0),
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Call CLIP server with valid_captions.csv for testing.")
    p.add_argument("--base-url", default="http://127.0.0.1:18080")
    p.add_argument(
        "--csv",
        default=str(
            (Path(__file__).resolve().parents[3] / "SFT" / "OFT_for_SD" / "Dataset" / "Exps" / "PointillismHalf" / "valid_captions.csv")
        ),
    )
    p.add_argument("--path-col", default="path")
    p.add_argument("--caption-col", default="caption")
    p.add_argument("--image-root", default=None, help="当 CSV 里是相对路径时，用该 root 拼接。")
    p.add_argument(
        "--exts",
        default=".jpg,.jpeg,.png,.webp",
        help="当 path 列没有扩展名（比如用 id 列）时，按这些扩展名依次尝试。",
    )
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条；0 表示不限制。")

    p.add_argument("--request-batch", type=int, default=16, help="每个 HTTP 请求包含多少 pairs。")
    p.add_argument("--concurrency", type=int, default=8, help="并发请求数（>1 可测试服务端动态 batch）。")
    p.add_argument("--timeout-s", type=int, default=120)
    p.add_argument("--out-csv", default=None, help="输出 CSV 路径。默认在输入 CSV 同目录生成 *.clip_scores.csv")
    # Backward/compat alias (some users prefer --output)
    p.add_argument("--output", dest="out_csv", default=None, help="--out-csv 的别名")
    return p


def main() -> int:
    args = build_argparser().parse_args()

    csv_path = os.path.abspath(args.csv)
    if not os.path.isfile(csv_path):
        print(f"[ERROR] CSV 不存在：{csv_path}", file=sys.stderr)
        return 2

    exts = [x.strip() for x in str(args.exts).split(",") if x.strip()]
    items, missing = _read_items(
        csv_path,
        path_col=args.path_col,
        caption_col=args.caption_col,
        image_root=args.image_root,
        limit=args.limit,
        exts=exts,
    )

    print(f"[INFO] 可用样本数: {len(items)}")
    print(f"[INFO] 缺失/不可用样本数(路径或caption缺失/图片不存在): {len(missing)}")
    if len(items) == 0:
        print(
            "[HINT] 你的 CSV 里很多 `path=nan`，或图片文件不在当前机器。你可以：\n"
            "  - 确认图片文件是否存在\n"
            "  - 或用 --image-root 指定图片根目录，让相对路径能拼成绝对路径",
            file=sys.stderr,
        )
        return 3

    base_url = args.base_url.rstrip("/")
    endpoint = f"{base_url}/v1/clip/score_pairs"

    req_batches = list(_chunks(items, max(1, int(args.request_batch))))

    def _call_one(batch: List[RowItem]) -> Tuple[List[int], List[float], List[float], float]:
        payload = {
            "pairs": [{"image_path": it.image_path, "text": it.caption} for it in batch],
        }
        t0 = time.perf_counter()
        out = _post_json(endpoint, payload, timeout_s=int(args.timeout_s))
        dt = time.perf_counter() - t0
        cos = [_safe_float(x) for x in out.get("cosine_sim", [])]
        logit = [_safe_float(x) for x in out.get("clip_logit", [])]
        ids = [it.idx for it in batch]
        return ids, cos, logit, dt

    cosine_by_idx: Dict[int, float] = {}
    logit_by_idx: Dict[int, float] = {}
    request_lat_s: List[float] = []

    conc = max(1, int(args.concurrency))
    t_all0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(_call_one, b) for b in req_batches]
        for fut in as_completed(futs):
            ids, cos, logit, dt = fut.result()
            request_lat_s.append(dt)
            for k, v in zip(ids, cos):
                cosine_by_idx[k] = v
            for k, v in zip(ids, logit):
                logit_by_idx[k] = v
    t_all = time.perf_counter() - t_all0

    cosine_all = [cosine_by_idx[it.idx] for it in items if it.idx in cosine_by_idx]
    logit_all = [logit_by_idx[it.idx] for it in items if it.idx in logit_by_idx]

    print("[INFO] cosine_sim summary:", _summary(cosine_all))
    print("[INFO] clip_logit summary:", _summary(logit_all))
    print(
        "[INFO] time report:",
        {
            "total_seconds": float(t_all),
            "num_pairs_scored": int(len(cosine_all)),
            "num_http_requests": int(len(req_batches)),
            "concurrency": int(conc),
            "request_batch": int(args.request_batch),
            "requests_latency": _latency_report(request_lat_s),
            "pairs_per_second": float(len(cosine_all) / t_all) if t_all > 0 else float("nan"),
        },
    )

    out_csv = args.out_csv
    if not out_csv:
        out_csv = os.path.splitext(csv_path)[0] + ".clip_scores.csv"

    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # 写回：保留原字段 + 追加 clip 分数
    with open(csv_path, "r", newline="", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in)
        fieldnames = list(reader.fieldnames or [])
        add_cols = ["__clip_cosine_sim", "__clip_logit"]
        for c in add_cols:
            if c not in fieldnames:
                fieldnames.append(c)

        with open(out_csv, "w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames)
            writer.writeheader()
            for i, row in enumerate(reader):
                row["__clip_cosine_sim"] = cosine_by_idx.get(i, "")
                row["__clip_logit"] = logit_by_idx.get(i, "")
                writer.writerow(row)

    print(f"[INFO] 输出已写入: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

