from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def _as_path(p: str) -> Path:
    return Path(p).expanduser().resolve()


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got: {type(data)}")
    return data


def _write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


@dataclass
class TrainConfig:
    # paths
    base_model_path: str = "./models/sd35"
    # 默认读取 RL_dataset/csv 下的切分文件（推荐）
    # 注意：路径按“运行时 cwd”解析；推荐在 sd35_rl_train/ 目录下运行脚本。
    train_prompts_path: str = "../RL_dataset/csv/synthetic_captions.train.csv"
    eval_prompts_path: str = "../RL_dataset/csv/synthetic_captions.val.csv"
    output_dir: str = "./outputs/run_001"
    resume_from: str = ""
    checkpoint_path: str = ""  # evaluate.py 用：指定要评测的 checkpoint 目录
    # 初始化 PEFT adapter（LoRA/OFT）。若设置，将以该 adapter 权重作为训练初始值。
    # 支持标准 PEFT 导出的目录（含 adapter_config.json + 权重文件）。
    init_adapter_path: str = ""

    # reward services
    vlm_endpoint: str = "http://127.0.0.1:9000/judge"
    clip_endpoint: str = "http://127.0.0.1:18080"
    vlm_model: str = "served-model"
    # vLLM/OpenAI: max completion tokens for VLM calls.
    # Keep it modest; too large will trigger vLLM validation errors (HTTP 400) and make all rewards invalid.
    vlm_max_tokens: int = 2048
    reward_timeout_sec: int = 30
    reward_max_retry: int = 3
    reward_retry_backoff_sec: float = 2.0
    reward_max_concurrency: int = 8
    enable_reward_cache: bool = True

    # rollout
    group_size: int = 4
    # rollout 时对同一 prompt 的 seeds 做 batch 的大小（<=group_size）。
    # 1 = 逐张生成（最省显存但最慢）；建议设为 group_size 以显著提升吞吐。
    rollout_seed_batch_size: int = 1
    num_inference_steps: int = 20
    # Backward compatible: if you only set guidance_scale, both rollout/train will use it.
    guidance_scale: float = 4.5
    # Prefer setting these two for better control:
    # - rollout_guidance_scale: used only in image generation (trajectory capture)
    # - train_guidance_scale: used only in logp/KL computation during training
    rollout_guidance_scale: Optional[float] = None
    train_guidance_scale: Optional[float] = None
    height: int = 1024
    width: int = 1024
    scheduler_name: str = "flowmatch_euler"
    save_trajectory_latents: bool = True

    # training
    trainable_mode: str = "lora"
    num_epochs: int = 3
    train_batch_size: int = 2
    micro_batch_size: int = 1
    grad_accum_steps: int = 4
    group_accum_mode: bool = True
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    clip_eps: float = 0.2
    beta_kl: float = 0.01
    old_policy_update_interval: int = 100

    # reward weights
    reward_w_slot: float = 0.45
    reward_w_clip: float = 0.20
    reward_w_style: float = 0.20
    reward_w_artifact: float = 0.15

    # eval/save
    eval_every_steps: int = 100
    save_every_steps: int = 100
    # 日志：每隔多少个 optimizer step 输出一次进度/耗时（rank0）
    log_every_steps: int = 10
    # 日志：step 内分阶段进度的最小输出间隔（秒，rank0）。
    # 设为 0 表示禁用 step 内细粒度进度日志。
    step_progress_log_every_sec: float = 10.0
    max_checkpoints_to_keep: int = 5
    eval_num_seeds: int = 2
    eval_seed_list: str = ""

    # memory/parallel
    mixed_precision: str = "bf16"  # "no" | "fp16" | "bf16"
    gradient_checkpointing: bool = True
    enable_xformers: bool = True
    offload_old_policy: bool = True
    ddp: bool = True

    # misc
    seed: int = 42
    max_sequence_length: int = 256
    log_surrogate_sigma: float = 1.0

    # bookkeeping (not part of user-facing config)
    config_path: str = ""
    run_name: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Avoid leaking local absolute paths in dumps/checkpoints.
        # These fields are not required to restore training/eval.
        d.pop("config_path", None)
        return d

    def dump_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    # ----- derived paths -----
    @property
    def output_path(self) -> Path:
        return _as_path(self.output_dir)

    @property
    def checkpoints_dir(self) -> Path:
        return self.output_path / "checkpoints"

    @property
    def history_dir(self) -> Path:
        return self.output_path / "history"

    @property
    def manifests_dir(self) -> Path:
        return self.output_path / "manifests"

    @property
    def eval_dir(self) -> Path:
        return self.output_path / "eval"

    @property
    def samples_dir(self) -> Path:
        return self.output_path / "samples"

    def validate(self) -> None:
        tm = str(self.trainable_mode or "").strip().lower()
        if tm not in ("auto", "lora", "oft"):
            raise ValueError("trainable_mode must be one of: 'auto', 'lora', 'oft'")
        self.trainable_mode = tm
        if self.group_size <= 0:
            raise ValueError("group_size must be > 0")
        if int(self.rollout_seed_batch_size) <= 0:
            raise ValueError("rollout_seed_batch_size must be > 0")
        if int(self.rollout_seed_batch_size) > int(self.group_size):
            raise ValueError("rollout_seed_batch_size must be <= group_size")
        if self.train_batch_size <= 0:
            raise ValueError("train_batch_size must be > 0")
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be > 0")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be > 0")
        if int(self.log_every_steps) <= 0:
            raise ValueError("log_every_steps must be > 0")
        if float(self.step_progress_log_every_sec) < 0:
            raise ValueError("step_progress_log_every_sec must be >= 0")
        if self.rollout_gs <= 0:
            raise ValueError("rollout_guidance_scale must be > 0")
        if self.train_gs <= 0:
            raise ValueError("train_guidance_scale must be > 0")
        if self.height <= 0 or self.width <= 0:
            raise ValueError("height/width must be > 0")
        if self.reward_max_concurrency <= 0:
            raise ValueError("reward_max_concurrency must be > 0")
        if self.reward_timeout_sec <= 0:
            raise ValueError("reward_timeout_sec must be > 0")
        if int(self.vlm_max_tokens) <= 0:
            raise ValueError("vlm_max_tokens must be > 0")
        if self.reward_max_retry < 0:
            raise ValueError("reward_max_retry must be >= 0")
        if self.old_policy_update_interval <= 0:
            raise ValueError("old_policy_update_interval must be > 0")

        # diffusers StableDiffusion3Pipeline constraint
        # (this max_sequence_length is for SD3.5 text encoders, not for VLM reward).
        if int(self.max_sequence_length) > 512:
            # auto-clamp to avoid runtime ValueError from diffusers check_inputs()
            self.max_sequence_length = 512

        # reward weight sanity
        for k in ("reward_w_slot", "reward_w_clip", "reward_w_style", "reward_w_artifact"):
            v = float(getattr(self, k))
            if v < 0:
                raise ValueError(f"{k} must be >= 0")

        # paths
        if not _as_path(self.base_model_path).exists():
            raise FileNotFoundError(f"base_model_path not found: {self.base_model_path}")
        if not _as_path(self.train_prompts_path).exists():
            raise FileNotFoundError(f"train_prompts_path not found: {self.train_prompts_path}")
        if not _as_path(self.eval_prompts_path).exists():
            raise FileNotFoundError(f"eval_prompts_path not found: {self.eval_prompts_path}")
        # init adapter path: optional; validate existence only when provided
        if str(self.init_adapter_path or "").strip():
            if not _as_path(self.init_adapter_path).exists():
                raise FileNotFoundError(f"init_adapter_path not found: {self.init_adapter_path}")

    @property
    def rollout_gs(self) -> float:
        v = self.rollout_guidance_scale
        return float(self.guidance_scale if v is None else v)

    @property
    def train_gs(self) -> float:
        v = self.train_guidance_scale
        return float(self.guidance_scale if v is None else v)


def load_default_config(config_path: Path) -> TrainConfig:
    d = _read_yaml(config_path)
    cfg = TrainConfig(**{k: v for k, v in d.items() if hasattr(TrainConfig, k)})
    cfg.extra = {k: v for k, v in d.items() if not hasattr(TrainConfig, k)}
    cfg.config_path = str(config_path)
    return cfg


def merge_cli_overrides(cfg: TrainConfig, overrides: Dict[str, Any]) -> TrainConfig:
    for k, v in overrides.items():
        if v is None:
            continue
        if hasattr(cfg, k):
            setattr(cfg, k, v)
        else:
            cfg.extra[k] = v
    return cfg


def maybe_restore_from_resume(cfg: TrainConfig, *, cli_overrides: Dict[str, Any]) -> TrainConfig:
    """
    恢复规则：
    - 若 resume_from 非空，优先读取 checkpoint 内的 config snapshot 作为 base；
    - 然后再应用 CLI overrides（CLI 优先级最高）。
    """
    # NOTE:
    # `cfg` is created from YAML defaults first, so `cfg.resume_from` is usually empty here.
    # We must also look at CLI overrides to decide whether to restore.
    resume = str(cfg.resume_from or "").strip()
    if not resume:
        resume = str(cli_overrides.get("resume_from", "") or "").strip()
        if resume:
            cfg.resume_from = str(resume)
    if not resume:
        return cfg
    ckpt_dir = _as_path(resume)
    snapshot = ckpt_dir / "config_snapshot.yaml"
    if not snapshot.exists():
        # allow pointing to run dir; find latest in run/checkpoints/...
        raise FileNotFoundError(f"resume_from provided but config snapshot missing: {snapshot}")

    base = load_default_config(snapshot)
    # output_dir 以当前 CLI 传入为准（通常等于同一个 run 目录）
    if "output_dir" in cli_overrides and cli_overrides["output_dir"]:
        base.output_dir = str(cli_overrides["output_dir"])
    base.resume_from = str(resume)
    base = merge_cli_overrides(base, cli_overrides)
    return base


def maybe_restore_from_checkpoint_path(cfg: TrainConfig, *, cli_overrides: Dict[str, Any]) -> TrainConfig:
    """
    评测规则：
    - 若传入 --checkpoint_path <ckpt_dir>，优先读取该 checkpoint 的 config_snapshot.yaml 作为 base；
    - 然后再应用 CLI overrides（CLI 优先级最高）。
    这样 `scripts/evaluate.py` 不需要重复指定 base_model_path 等关键参数。
    """
    ckpt = None
    if "checkpoint_path" in cli_overrides and cli_overrides["checkpoint_path"]:
        ckpt = str(cli_overrides["checkpoint_path"]).strip()
    elif str(getattr(cfg, "checkpoint_path", "") or "").strip():
        ckpt = str(getattr(cfg, "checkpoint_path", "")).strip()

    if not ckpt:
        return cfg

    ckpt_dir = _as_path(ckpt)
    snapshot = ckpt_dir / "config_snapshot.yaml"
    if not snapshot.exists():
        return cfg

    base = load_default_config(snapshot)
    base.checkpoint_path = str(ckpt_dir)
    # output_dir 以当前 CLI 传入为准（通常等于同一个 run 目录）
    if "output_dir" in cli_overrides and cli_overrides["output_dir"]:
        base.output_dir = str(cli_overrides["output_dir"])
    base = merge_cli_overrides(base, cli_overrides)
    return base


def ensure_output_dirs(cfg: TrainConfig) -> None:
    cfg.output_path.mkdir(parents=True, exist_ok=True)
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cfg.history_dir.mkdir(parents=True, exist_ok=True)
    cfg.manifests_dir.mkdir(parents=True, exist_ok=True)
    cfg.eval_dir.mkdir(parents=True, exist_ok=True)
    cfg.samples_dir.mkdir(parents=True, exist_ok=True)

    _write_yaml(cfg.output_path / "effective_config.yaml", cfg.to_dict())

