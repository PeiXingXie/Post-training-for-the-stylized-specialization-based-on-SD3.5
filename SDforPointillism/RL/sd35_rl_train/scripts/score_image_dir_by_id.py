from __future__ import annotations

import argparse
import json
import os
import sys
import time
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _as_path(p: str) -> Path:
    return Path(p).expanduser().resolve()


def _split_csv(s: str) -> list[str]:
    xs = [x.strip() for x in (s or "").split(",")]
    return [x for x in xs if x]


def _parse_id_and_seed(path: Path) -> tuple[str, Optional[int]]:
    """
    Default convention:
      <id>_<seed>.png
    where <id> may contain underscores (e.g. val_0_1234.png -> id=val_0, seed=1234).
    Fallback:
      id = stem, seed = None
    """
    stem = path.stem
    # find last "_<digits>" suffix
    i = stem.rfind("_")
    if i > 0:
        maybe_seed = stem[i + 1 :]
        if maybe_seed.isdigit():
            return stem[:i], int(maybe_seed)
    return stem, None


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score existing images by aligning with prompts CSV/JSONL via id.")
    p.add_argument("--images_dir", type=str, required=True, help="Directory containing images to score.")
    p.add_argument("--prompts_path", type=str, required=True, help="CSV/TSV/JSONL with id/raw_caption/slots.*")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to write score outputs and cache.")
    p.add_argument("--glob", type=str, default="*.png", help="Image glob within images_dir (default: *.png).")

    # reward services
    p.add_argument("--vlm_endpoint", type=str, required=True)
    p.add_argument("--vlm_model", type=str, required=True)
    p.add_argument("--clip_endpoint", type=str, required=True)
    p.add_argument("--vlm_max_tokens", type=int, default=2048)
    p.add_argument("--reward_timeout_sec", type=int, default=30)
    p.add_argument("--reward_max_retry", type=int, default=3)
    p.add_argument("--reward_retry_backoff_sec", type=float, default=2.0)
    p.add_argument("--reward_max_concurrency", type=int, default=16)
    p.add_argument("--enable_reward_cache", type=str, default="true", choices=["true", "false"])

    # weights
    p.add_argument("--reward_w_slot", type=float, default=0.45)
    p.add_argument("--reward_w_clip", type=float, default=0.20)
    p.add_argument("--reward_w_style", type=float, default=0.20)
    p.add_argument("--reward_w_artifact", type=float, default=0.15)

    # output
    p.add_argument("--out_jsonl", type=str, default="", help="Override output jsonl path (default: output_dir/eval/score_images.jsonl).")
    p.add_argument("--out_json", type=str, default="", help="Override output summary json path (default: output_dir/eval/score_images.json).")
    p.add_argument("--log_every", type=int, default=50, help="Progress log frequency (in images).")
    return p


def _bool(s: str) -> bool:
    return str(s).strip().lower() == "true"


@dataclass(frozen=True)
class ImageItem:
    image_path: Path
    image_id: str
    seed: Optional[int]

@dataclass
class OnlineStats:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_v: float = float("inf")
    max_v: float = float("-inf")

    def add(self, x: float) -> None:
        v = float(x)
        self.n += 1
        if v < self.min_v:
            self.min_v = v
        if v > self.max_v:
            self.max_v = v
        delta = v - self.mean
        self.mean += delta / self.n
        delta2 = v - self.mean
        self.m2 += delta * delta2

    def to_dict(self) -> Dict[str, Any]:
        if self.n <= 0:
            return {"count": 0}
        if self.n == 1:
            std = 0.0
        else:
            std = math.sqrt(max(0.0, self.m2 / (self.n - 1)))
        return {
            "count": int(self.n),
            "mean": float(self.mean),
            "std": float(std),
            "min": float(self.min_v),
            "max": float(self.max_v),
        }


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_argparser().parse_args()
    t0 = time.perf_counter()

    images_dir = _as_path(args.images_dir)
    out_dir = _as_path(args.output_dir)
    out_eval = out_dir / "eval"
    out_eval.mkdir(parents=True, exist_ok=True)

    out_jsonl = _as_path(args.out_jsonl) if str(args.out_jsonl or "").strip() else (out_eval / "score_images.jsonl")
    out_json = _as_path(args.out_json) if str(args.out_json or "").strip() else (out_eval / "score_images.json")

    # load prompts -> id map
    from src.data.prompt_dataset import PromptDataset, extract_slot_dict

    ds = PromptDataset.from_path(str(args.prompts_path))
    by_id: Dict[str, Any] = {}
    for it in ds.items:
        pid = str(it.prompt_id)
        by_id[pid] = {
            "prompt_id": pid,
            "prompt": str(it.prompt),
            "slot_dict": extract_slot_dict(it.metadata),
        }

    # collect images
    imgs: List[ImageItem] = []
    for p in sorted(images_dir.glob(str(args.glob))):
        if not p.is_file():
            continue
        iid, seed = _parse_id_and_seed(p)
        imgs.append(ImageItem(image_path=p, image_id=iid, seed=seed))
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | INFO | score | images={len(imgs)} prompts={len(ds.items)}", flush=True)

    # build reward computer
    from src.reward.aggregator import RewardWeights
    from src.reward.reward_client import RewardComputer, RewardRequest
    from src.reward.cache_store import SqliteCacheStore
    from src.utils.retry import RetryConfig
    from src.reward.clip_client import ClipClient
    from src.reward.vlm_client import VLMJudgeClient

    cache = None
    if _bool(args.enable_reward_cache):
        cache = SqliteCacheStore(out_dir / "reward_cache" / "reward_cache.sqlite3")

    retry = RetryConfig(
        timeout_sec=float(args.reward_timeout_sec),
        max_retry=int(args.reward_max_retry),
        backoff_sec=float(args.reward_retry_backoff_sec),
    )
    vlm = VLMJudgeClient(
        endpoint=str(args.vlm_endpoint),
        model=str(args.vlm_model),
        max_tokens=int(args.vlm_max_tokens),
        timeout_sec=float(args.reward_timeout_sec),
        retry=retry,
        cache=cache,
        enable_cache=_bool(args.enable_reward_cache),
    )
    clip = ClipClient(
        endpoint=str(args.clip_endpoint),
        timeout_sec=float(args.reward_timeout_sec),
        retry=retry,
        cache=cache,
        enable_cache=_bool(args.enable_reward_cache),
    )

    clients = type("RewardClients", (), {"vlm": vlm, "clip": clip})()
    reward_comp = RewardComputer(
        clients,
        weights=RewardWeights(
            w_slot=float(args.reward_w_slot),
            w_clip=float(args.reward_w_clip),
            w_style=float(args.reward_w_style),
            w_artifact=float(args.reward_w_artifact),
        ),
        max_concurrency=int(args.reward_max_concurrency),
    )

    # score in batches
    rows_out: List[Dict[str, Any]] = []
    invalid = 0
    total = 0
    scored = 0
    t_score = 0.0
    log_every = max(1, int(args.log_every))
    valid = 0
    invalid_reasons = Counter()

    st_slot = OnlineStats()
    st_clip = OnlineStats()
    st_style = OnlineStats()
    st_artifact = OnlineStats()
    st_total = OnlineStats()
    st_retry = OnlineStats()

    def _flush_rows(rs: List[Dict[str, Any]]) -> None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("a", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # reset output
    if out_jsonl.exists():
        out_jsonl.unlink()

    batch: List[RewardRequest] = []
    batch_meta: List[ImageItem] = []
    bs = max(1, int(args.reward_max_concurrency))

    for im in imgs:
        total += 1
        m = by_id.get(im.image_id)
        if m is None:
            invalid += 1
            invalid_reasons["id_not_found_in_prompts"] += 1
            rows_out.append(
                {
                    "prompt_id": im.image_id,
                    "seed": im.seed,
                    "image_path": str(im.image_path),
                    "valid_sample": False,
                    "invalid_reason": "id_not_found_in_prompts",
                }
            )
            continue

        batch.append(RewardRequest(raw_caption=m["prompt"], image_path=str(im.image_path), slot_dict=m["slot_dict"]))
        batch_meta.append(im)
        if len(batch) >= bs:
            tb0 = time.perf_counter()
            rr_list = reward_comp.score_requests(batch)
            tb1 = time.perf_counter()
            t_score += float(tb1 - tb0)
            out_rows = []
            for rreq, rres, meta in zip(batch, rr_list, batch_meta):
                if not rres.valid_sample:
                    invalid_reasons[str(rres.invalid_reason or "reward_invalid")] += 1
                out_rows.append(
                    {
                        "prompt_id": meta.image_id,
                        "prompt": str(rreq.raw_caption),
                        "seed": meta.seed,
                        "image_path": str(meta.image_path),
                        "slot": rres.slot,
                        "clip": rres.clip,
                        "style": rres.style,
                        "artifact": rres.artifact,
                        "total_reward": rres.total,
                        "valid_sample": bool(rres.valid_sample),
                        "invalid_reason": str(rres.invalid_reason or ""),
                        "retry_count": int(rres.retry_count),
                    }
                )
                if not rres.valid_sample:
                    invalid += 1
                else:
                    valid += 1
                    # valid: all four sub-metrics are floats
                    st_slot.add(float(rres.slot))
                    st_clip.add(float(rres.clip))
                    st_style.add(float(rres.style))
                    st_artifact.add(float(rres.artifact))
                    st_total.add(float(rres.total))
                    st_retry.add(float(rres.retry_count))
                scored += 1
            _flush_rows(out_rows)
            batch, batch_meta = [], []

            if (scored % log_every) == 0:
                elapsed = time.perf_counter() - t0
                ips = (scored / t_score) if t_score > 1e-6 else 0.0
                eta = ((len(imgs) - scored) / ips) if ips > 1e-6 else 0.0
                print(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} | INFO | score | progress {scored}/{len(imgs)} "
                    f"invalid={invalid} elapsed={elapsed:.1f}s eta={eta:.1f}s imgs/s={ips:.2f}",
                    flush=True,
                )

    if batch:
        tb0 = time.perf_counter()
        rr_list = reward_comp.score_requests(batch)
        tb1 = time.perf_counter()
        t_score += float(tb1 - tb0)
        out_rows = []
        for rreq, rres, meta in zip(batch, rr_list, batch_meta):
            if not rres.valid_sample:
                invalid_reasons[str(rres.invalid_reason or "reward_invalid")] += 1
            out_rows.append(
                {
                    "prompt_id": meta.image_id,
                    "prompt": str(rreq.raw_caption),
                    "seed": meta.seed,
                    "image_path": str(meta.image_path),
                    "slot": rres.slot,
                    "clip": rres.clip,
                    "style": rres.style,
                    "artifact": rres.artifact,
                    "total_reward": rres.total,
                    "valid_sample": bool(rres.valid_sample),
                    "invalid_reason": str(rres.invalid_reason or ""),
                    "retry_count": int(rres.retry_count),
                }
            )
            if not rres.valid_sample:
                invalid += 1
            else:
                valid += 1
                st_slot.add(float(rres.slot))
                st_clip.add(float(rres.clip))
                st_style.add(float(rres.style))
                st_artifact.add(float(rres.artifact))
                st_total.add(float(rres.total))
                st_retry.add(float(rres.retry_count))
            scored += 1
        _flush_rows(out_rows)

    # summary
    payload = {
        "images_dir": str(images_dir),
        "prompts_path": str(_as_path(args.prompts_path)),
        "output_jsonl": str(out_jsonl),
        "total_count": int(total),
        "valid_count": int(valid),
        "invalid_count": int(invalid),
        "invalid_ratio": float(invalid / total) if total > 0 else 0.0,
        "weights": {
            "reward_w_slot": float(args.reward_w_slot),
            "reward_w_clip": float(args.reward_w_clip),
            "reward_w_style": float(args.reward_w_style),
            "reward_w_artifact": float(args.reward_w_artifact),
        },
        "stats": {
            "slot": st_slot.to_dict(),
            "clip": st_clip.to_dict(),
            "style": st_style.to_dict(),
            "artifact": st_artifact.to_dict(),
            "total_reward": st_total.to_dict(),
            "retry_count": st_retry.to_dict(),
        },
        "invalid_reason_top": invalid_reasons.most_common(20),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        reward_comp.close()
    except Exception:
        pass
    if cache is not None:
        cache.close()

    print(f"Saved: {out_jsonl}")
    print(f"Saved: {out_json}")
    elapsed = time.perf_counter() - t0
    ips = (scored / t_score) if t_score > 1e-6 else 0.0
    print(
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | INFO | score | done scored={scored}/{len(imgs)} invalid={invalid} "
        f"score_time={t_score:.1f}s elapsed={elapsed:.1f}s imgs/s={ips:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

