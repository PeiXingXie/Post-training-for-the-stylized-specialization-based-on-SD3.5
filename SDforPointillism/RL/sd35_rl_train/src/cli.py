from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from .config import (
    TrainConfig,
    ensure_output_dirs,
    load_default_config,
    maybe_restore_from_resume,
    maybe_restore_from_checkpoint_path,
    merge_cli_overrides,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_config_path() -> str:
    return str((_project_root() / "configs" / "default.yaml").resolve())


def _add_common_args(p: argparse.ArgumentParser) -> None:
    # basic paths
    p.add_argument("--config", type=str, default=_default_config_path())
    p.add_argument("--base_model_path", type=str, default=None)
    p.add_argument("--train_prompts_path", type=str, default=None)
    p.add_argument("--eval_prompts_path", type=str, default=None)
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--init_adapter_path", type=str, default=None)

    # reward endpoints
    p.add_argument("--vlm_endpoint", type=str, default=None)
    p.add_argument("--clip_endpoint", type=str, default=None)
    p.add_argument("--vlm_model", type=str, default=None)
    p.add_argument("--vlm_max_tokens", type=int, default=None)
    p.add_argument("--reward_timeout_sec", type=int, default=None)
    p.add_argument("--reward_max_retry", type=int, default=None)
    p.add_argument("--reward_retry_backoff_sec", type=float, default=None)
    p.add_argument("--reward_max_concurrency", type=int, default=None)
    p.add_argument("--enable_reward_cache", type=str, default=None, choices=["true", "false"])

    # rollout
    p.add_argument("--group_size", type=int, default=None)
    p.add_argument("--rollout_seed_batch_size", type=int, default=None)
    p.add_argument("--num_inference_steps", type=int, default=None)
    p.add_argument("--guidance_scale", type=float, default=None)
    p.add_argument("--rollout_guidance_scale", type=float, default=None)
    p.add_argument("--train_guidance_scale", type=float, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--scheduler_name", type=str, default=None)
    p.add_argument("--save_trajectory_latents", type=str, default=None, choices=["true", "false"])

    # training
    p.add_argument("--trainable_mode", type=str, default=None)
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--train_batch_size", type=int, default=None)
    p.add_argument("--micro_batch_size", type=int, default=None)
    p.add_argument("--grad_accum_steps", type=int, default=None)
    p.add_argument("--group_accum_mode", type=str, default=None, choices=["true", "false"])
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--max_grad_norm", type=float, default=None)
    p.add_argument("--clip_eps", type=float, default=None)
    p.add_argument("--beta_kl", type=float, default=None)
    p.add_argument("--old_policy_update_interval", type=int, default=None)

    # reward weights
    p.add_argument("--reward_w_slot", type=float, default=None)
    p.add_argument("--reward_w_clip", type=float, default=None)
    p.add_argument("--reward_w_style", type=float, default=None)
    p.add_argument("--reward_w_artifact", type=float, default=None)

    # eval/save
    p.add_argument("--eval_every_steps", type=int, default=None)
    p.add_argument("--save_every_steps", type=int, default=None)
    p.add_argument("--log_every_steps", type=int, default=None)
    p.add_argument("--step_progress_log_every_sec", type=float, default=None)
    p.add_argument("--max_checkpoints_to_keep", type=int, default=None)
    p.add_argument("--eval_num_seeds", type=int, default=None)
    p.add_argument("--eval_seed_list", type=str, default=None)

    # memory/parallel
    p.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    p.add_argument("--gradient_checkpointing", type=str, default=None, choices=["true", "false"])
    p.add_argument("--enable_xformers", type=str, default=None, choices=["true", "false"])
    p.add_argument("--offload_old_policy", type=str, default=None, choices=["true", "false"])
    p.add_argument("--ddp", type=str, default=None, choices=["true", "false"])

    # misc
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max_sequence_length", type=int, default=None)
    p.add_argument("--log_surrogate_sigma", type=float, default=None)


def build_train_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    _add_common_args(p)
    return p


def build_eval_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    _add_common_args(p)
    p.add_argument("--checkpoint_path", type=str, default=None)
    return p


def build_export_best_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--config", type=str, default=_default_config_path())
    return p


def _str2bool(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip().lower()
        if s == "true":
            return True
        if s == "false":
            return False
    return v


def _namespace_to_overrides(ns: argparse.Namespace) -> Dict[str, Any]:
    d = vars(ns).copy()
    d.pop("config", None)
    # normalize bool-ish flags
    for k in list(d.keys()):
        d[k] = _str2bool(d[k])
    return d


def parse_and_load_config(parser: argparse.ArgumentParser) -> TrainConfig:
    ns = parser.parse_args()
    config_path = Path(str(getattr(ns, "config", _default_config_path()))).expanduser().resolve()

    cfg = load_default_config(config_path)
    overrides = _namespace_to_overrides(ns)
    cfg = maybe_restore_from_resume(cfg, cli_overrides=overrides)
    cfg = maybe_restore_from_checkpoint_path(cfg, cli_overrides=overrides)
    cfg = merge_cli_overrides(cfg, overrides)

    # export_best: only needs output_dir
    if getattr(ns, "output_dir", None) is not None:
        cfg.output_dir = str(ns.output_dir)

    cfg.validate()
    ensure_output_dirs(cfg)

    # 输出最终生效配置（stdout）
    print(cfg.dump_json(), flush=True)
    return cfg

