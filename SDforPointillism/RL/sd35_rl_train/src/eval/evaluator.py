from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ..config import TrainConfig
from ..data.eval_dataset import EvalDataset, parse_seed_list
from ..data.prompt_dataset import extract_slot_dict
from ..distributed import init_distributed
from ..models.sd35_policy import build_sd35_policy
from ..models.lora import set_lora_state_dict
from ..reward.reward_client import RewardComputer, RewardRequest, build_reward_clients
from ..reward.aggregator import RewardWeights
from ..rollout.generator import RolloutGenerator
from ..rollout.storage import build_rollout_paths, eval_step_dir, trajectory_dir
from .metrics import summarize_rewards
from ..utils.logger import setup_logging


def _load_lora_from_ckpt(ckpt_dir: Path) -> dict:
    p = ckpt_dir / "lora_state.pt"
    if not p.exists():
        raise FileNotFoundError(f"missing lora_state.pt in {ckpt_dir}")
    return torch.load(str(p), map_location="cpu")


def run_evaluation(cfg: TrainConfig) -> None:
    if not str(cfg.checkpoint_path or "").strip():
        raise ValueError("evaluate requires --checkpoint_path")

    dist = init_distributed(mixed_precision=str(cfg.mixed_precision), ddp=bool(cfg.ddp), grad_accum_steps=1)
    logger = setup_logging(log_dir=cfg.output_path / "logs", rank=dist.rank)

    ckpt_dir = Path(cfg.checkpoint_path).expanduser().resolve()
    step = int(ckpt_dir.name.split("_")[-1]) if ckpt_dir.name.startswith("step_") else 0

    policy = build_sd35_policy(cfg, device=dist.device)
    lora_sd = _load_lora_from_ckpt(ckpt_dir)
    set_lora_state_dict(policy.peft_transformer, lora_sd)
    policy.peft_transformer.eval()

    reward_clients, cache_store = build_reward_clients(cfg)
    reward_comp = RewardComputer(
        reward_clients,
        weights=RewardWeights(
            w_slot=float(cfg.reward_w_slot),
            w_clip=float(cfg.reward_w_clip),
            w_style=float(cfg.reward_w_style),
            w_artifact=float(cfg.reward_w_artifact),
        ),
        max_concurrency=int(cfg.reward_max_concurrency),
    )

    ds = EvalDataset.from_path(cfg.eval_prompts_path)
    seeds = parse_seed_list(cfg.eval_seed_list, eval_num_seeds=int(cfg.eval_num_seeds))

    paths = build_rollout_paths(cfg.output_path)
    img_dir = eval_step_dir(paths, step)
    traj_dir = trajectory_dir(paths, step, split="eval")
    roll_gen = RolloutGenerator(cfg, policy=policy, device=dist.device)

    # evaluate (main process only writes)
    slots: List[float] = []
    clips: List[float] = []
    styles: List[float] = []
    artifacts: List[float] = []
    totals: List[float] = []
    invalid = 0
    total = 0

    details = []
    for item in ds.items:
        # fixed seed list per prompt
        group_samples = roll_gen.generate_group(
            prompt_id=item.prompt_id,
            prompt=item.prompt,
            seeds=list(seeds),
            out_dir=img_dir,
            traj_dir=traj_dir,
        )
        total += len(group_samples)
        slot_dict = extract_slot_dict(item.metadata)
        reqs = [RewardRequest(raw_caption=item.prompt, image_path=s.image_path, slot_dict=slot_dict) for s in group_samples]
        rr_list = reward_comp.score_requests(reqs)
        for s, rr in zip(group_samples, rr_list):
            details.append(
                {
                    "prompt_id": item.prompt_id,
                    "prompt": item.prompt,
                    "seed": s.seed,
                    "image_path": s.image_path,
                    "slot": rr.slot,
                    "clip": rr.clip,
                    "style": rr.style,
                    "artifact": rr.artifact,
                    "total_reward": rr.total,
                    "valid_sample": rr.valid_sample,
                    "invalid_reason": rr.invalid_reason,
                }
            )
            if not rr.valid_sample:
                invalid += 1
                continue
            slots.append(float(rr.slot))
            clips.append(float(rr.clip))
            styles.append(float(rr.style))
            artifacts.append(float(rr.artifact))
            totals.append(float(rr.total))

    summary = summarize_rewards(
        slots=slots,
        clips=clips,
        styles=styles,
        artifacts=artifacts,
        totals=totals,
        invalid_count=int(invalid),
        total_count=int(total),
    )

    if dist.is_main_process:
        eval_dir = cfg.eval_dir
        eval_dir.mkdir(parents=True, exist_ok=True)
        out_json = eval_dir / f"eval_step_{int(step):06d}.json"
        payload = {
            "step": int(step),
            "checkpoint_path": str(ckpt_dir),
            "mean_slot": summary.mean_slot,
            "mean_clip": summary.mean_clip,
            "mean_style": summary.mean_style,
            "mean_artifact": summary.mean_artifact,
            "mean_total_reward": summary.mean_total_reward,
            "invalid_count": summary.invalid_count,
            "invalid_ratio": summary.invalid_ratio,
            "samples_dir": str(img_dir),
            "details_jsonl": str(eval_dir / f"eval_step_{int(step):06d}.jsonl"),
        }
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        (eval_dir / f"eval_step_{int(step):06d}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in details) + "\n",
            encoding="utf-8",
        )
        logger.info(f"Saved eval summary: {out_json}")

    if cache_store is not None:
        cache_store.close()
    try:
        reward_comp.close()
    except Exception:
        pass

