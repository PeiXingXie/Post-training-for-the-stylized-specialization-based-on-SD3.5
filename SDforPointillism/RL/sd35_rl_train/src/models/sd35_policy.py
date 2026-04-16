from __future__ import annotations

import contextlib
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.checkpoint import checkpoint as _torch_checkpoint
import types

from ..config import TrainConfig
from ..utils.memory import free_tensors
from .lora import (
    LoRAConfig,
    OFTConfig,
    inject_lora_to_transformer,
    inject_oft_to_transformer,
    get_lora_state_dict,
    set_lora_state_dict,
)


def resolve_dtype(mixed_precision: str, *, device: torch.device) -> torch.dtype:
    mp = (mixed_precision or "no").lower()
    if device.type != "cuda":
        return torch.float32
    if mp == "bf16":
        return torch.bfloat16
    if mp == "fp16":
        return torch.float16
    return torch.float32


@dataclass
class SD35Policy:
    pipe: Any
    peft_transformer: Any
    device: torch.device
    dtype: torch.dtype
    max_sequence_length: int

    def lora_state_dict_cpu(self) -> dict:
        sd = get_lora_state_dict(self.peft_transformer)
        return {k: v.detach().to("cpu") for k, v in sd.items()}

    def load_lora_state(self, state_dict: dict) -> None:
        set_lora_state_dict(self.peft_transformer, state_dict)

    def freeze_base(self) -> None:
        # task card: freeze VAE/text encoder/tokenizer/reward model; train LoRA only
        self.pipe.vae.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        if getattr(self.pipe, "text_encoder_2", None) is not None:
            self.pipe.text_encoder_2.requires_grad_(False)
        if getattr(self.pipe, "text_encoder_3", None) is not None:
            self.pipe.text_encoder_3.requires_grad_(False)
        # transformer base weights already frozen before peft injection

    def encode_prompt(self, prompts: List[str], *, guidance_scale: float) -> Dict[str, torch.Tensor]:
        """
        兼容 SD3 的 encode_prompt 接口（prompt_2/prompt_3）。
        返回 dict，包含 cond/uncond embeds（若开启 CFG）。
        """
        do_cfg = float(guidance_scale) > 1.0
        out = self.pipe.encode_prompt(
            prompt=prompts,
            prompt_2=prompts,
            prompt_3=prompts,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=do_cfg,
            max_sequence_length=int(self.max_sequence_length),
        )
        if not isinstance(out, tuple):
            raise RuntimeError(f"Unexpected encode_prompt type: {type(out)}")

        if do_cfg:
            if len(out) != 4:
                raise RuntimeError(f"Unexpected encode_prompt length (cfg): {len(out)}")
            prompt_embeds, neg_prompt_embeds, pooled, neg_pooled = out
            return {
                "prompt_embeds": prompt_embeds.to(self.device, dtype=self.dtype),
                "neg_prompt_embeds": neg_prompt_embeds.to(self.device, dtype=self.dtype),
                "pooled": pooled.to(self.device, dtype=self.dtype),
                "neg_pooled": neg_pooled.to(self.device, dtype=self.dtype),
            }
        else:
            if len(out) == 4:
                prompt_embeds, _neg, pooled, _negp = out
            elif len(out) == 2:
                prompt_embeds, pooled = out
            else:
                raise RuntimeError(f"Unexpected encode_prompt length (no-cfg): {len(out)}")
            return {
                "prompt_embeds": prompt_embeds.to(self.device, dtype=self.dtype),
                "pooled": pooled.to(self.device, dtype=self.dtype),
            }

    def predict_denoise(self, latents: torch.Tensor, timestep: torch.Tensor, enc: Dict[str, torch.Tensor], *, guidance_scale: float) -> torch.Tensor:
        """
        返回 CFG 合并后的 transformer 输出（形状与 latents 一致）。
        """
        do_cfg = float(guidance_scale) > 1.0
        if do_cfg:
            lat_in = torch.cat([latents, latents], dim=0)
            ts_in = torch.cat([timestep, timestep], dim=0)
            emb = torch.cat([enc["neg_prompt_embeds"], enc["prompt_embeds"]], dim=0)
            pooled = torch.cat([enc["neg_pooled"], enc["pooled"]], dim=0)
            out = self.peft_transformer(
                hidden_states=lat_in,
                timestep=ts_in,
                encoder_hidden_states=emb,
                pooled_projections=pooled,
                joint_attention_kwargs=None,
                return_dict=False,
            )[0]
            uncond, cond = out.chunk(2, dim=0)
            return uncond + float(guidance_scale) * (cond - uncond)

        out = self.peft_transformer(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=enc["prompt_embeds"],
            pooled_projections=enc["pooled"],
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]
        return out


def _checkpoint(fn, *args):
    """
    Torch checkpoint wrapper (compat across torch versions).
    Prefer non-reentrant mode when available to avoid the "inputs require grad" constraint.
    """
    try:
        sig = inspect.signature(_torch_checkpoint)
        if "use_reentrant" in sig.parameters:
            return _torch_checkpoint(fn, *args, use_reentrant=False)
    except Exception:
        pass
    return _torch_checkpoint(fn, *args)


def build_sd35_policy(cfg: TrainConfig, *, device: torch.device) -> SD35Policy:
    """
    加载 SD3.5 pipeline，并在 transformer 上注入可训练 PEFT（LoRA/OFT）。
    若 cfg.init_adapter_path 非空，则优先从该 adapter 目录加载作为训练初始值。
    """
    from diffusers import StableDiffusion3Pipeline

    dtype = resolve_dtype(cfg.mixed_precision, device=device)
    pipe = StableDiffusion3Pipeline.from_pretrained(
        cfg.base_model_path,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)

    # VAE decode dtype safety:
    # Some diffusers versions do not automatically cast `latents` to `vae.dtype` before decode,
    # which can crash conv2d with "input dtype != bias dtype". We force-align the input dtype here.
    try:
        _orig_decode = pipe.vae.decode

        def _decode_with_dtype(self, z, *args, **kwargs):
            if isinstance(z, torch.Tensor):
                z = z.to(device=device, dtype=self.dtype)
            return _orig_decode(z, *args, **kwargs)

        pipe.vae.decode = types.MethodType(_decode_with_dtype, pipe.vae)
    except Exception:
        pass

    # 冻结 transformer base weights -> 注入/加载 PEFT
    pipe.transformer.requires_grad_(False)
    init_adapter = str(getattr(cfg, "init_adapter_path", "") or "").strip()
    tm = str(getattr(cfg, "trainable_mode", "lora") or "lora").strip().lower()

    if init_adapter:
        # Load existing PEFT adapter (LoRA/OFT) as initialization.
        # We intentionally use PeftModel.from_pretrained so that adapter_config.json defines the PEFT type.
        from peft import PeftModel

        try:
            peft_transformer = PeftModel.from_pretrained(
                pipe.transformer,
                init_adapter,
                is_trainable=True,
            )
        except Exception as e:
            raise RuntimeError(
                "Failed to load init_adapter_path as a PEFT adapter. "
                "Make sure the directory contains adapter_config.json and a weights file "
                "(e.g. adapter_model.safetensors / pytorch_model.bin). "
                f"init_adapter_path={init_adapter}"
            ) from e

        # Best-effort: report mismatch (do not hard-fail; loading dictates the actual PEFT type).
        try:
            cfg_map = getattr(peft_transformer, "peft_config", None)
            if isinstance(cfg_map, dict) and len(cfg_map) > 0:
                any_cfg = next(iter(cfg_map.values()))
                detected = str(getattr(any_cfg, "peft_type", "") or "").strip().lower()
                if tm not in ("auto", "", detected) and detected:
                    print(
                        f"[warn] trainable_mode='{tm}' but init_adapter peft_type='{detected}'. "
                        f"Proceeding with loaded adapter type.",
                        flush=True,
                    )
        except Exception:
            pass

    else:
        # Create a new trainable adapter from scratch.
        if tm in ("auto", "lora", ""):
            peft_transformer = inject_lora_to_transformer(pipe.transformer, LoRAConfig())
        elif tm == "oft":
            peft_transformer = inject_oft_to_transformer(pipe.transformer, OFTConfig())
        else:
            raise ValueError(f"Unsupported trainable_mode: {tm}")

    peft_transformer.train()
    pipe.transformer = peft_transformer

    pol = SD35Policy(
        pipe=pipe,
        peft_transformer=peft_transformer,
        device=device,
        dtype=dtype,
        max_sequence_length=int(cfg.max_sequence_length),
    )
    pol.freeze_base()

    # memory optimizations
    if bool(cfg.gradient_checkpointing) and hasattr(peft_transformer, "gradient_checkpointing_enable"):
        peft_transformer.gradient_checkpointing_enable()
    if bool(cfg.enable_xformers):
        with contextlib.suppress(Exception):
            pipe.enable_xformers_memory_efficient_attention()
    return pol


@contextlib.contextmanager
def temporary_lora(policy: SD35Policy, state_dict: dict):
    """
    临时切换 LoRA（用于 old policy 计算），结束后恢复原状态。
    """
    cur = get_lora_state_dict(policy.peft_transformer)
    try:
        set_lora_state_dict(policy.peft_transformer, state_dict)
        yield
    finally:
        set_lora_state_dict(policy.peft_transformer, cur)


def compute_surrogate_from_latents(
    policy: SD35Policy,
    *,
    prompt: str,
    latents_traj: List[torch.Tensor],
    timesteps: List[torch.Tensor],
    guidance_scale: float,
    sigma: float,
    detach: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    以“轨迹上 latents 的增量”为观测 target，构造 step-wise surrogate logprob：
      logp ~= - sum_t || pred_t - (x_{t+1}-x_t) ||^2 / (2*sigma^2)

    返回：
    - logp: shape []
    - mse_mean: 便于调试/记录
    """
    device = policy.device
    enc = policy.encode_prompt([prompt], guidance_scale=guidance_scale)

    sig2 = float(max(1e-8, float(sigma) ** 2))
    mse_sum = torch.zeros((), device=device, dtype=torch.float32)
    mse_count = torch.zeros((), device=device, dtype=torch.float32)

    for i in range(len(timesteps)):
        x_t = latents_traj[i].to(device=device, dtype=policy.dtype)
        x_next = latents_traj[i + 1].to(device=device, dtype=policy.dtype)
        target = (x_next - x_t).to(dtype=policy.dtype)

        ts = timesteps[i].to(device=device)
        if ts.ndim == 0:
            ts = ts.view(1)
        ts = ts.expand(x_t.shape[0])

        # This loop runs N times (num_inference_steps). If detach=False, autograd would otherwise
        # keep activations for all steps and easily OOM. Use checkpoint per-step to trade compute for memory.
        if detach:
            pred = policy.predict_denoise(x_t, ts, enc, guidance_scale=guidance_scale)
        else:
            do_cfg = float(guidance_scale) > 1.0
            if do_cfg:
                neg_emb = enc["neg_prompt_embeds"]
                emb = enc["prompt_embeds"]
                neg_pooled = enc["neg_pooled"]
                pooled = enc["pooled"]

                def _fn(_x: torch.Tensor, _ts: torch.Tensor, _neg_emb: torch.Tensor, _emb: torch.Tensor, _neg_pooled: torch.Tensor, _pooled: torch.Tensor) -> torch.Tensor:
                    lat_in = torch.cat([_x, _x], dim=0)
                    ts_in = torch.cat([_ts, _ts], dim=0)
                    e = torch.cat([_neg_emb, _emb], dim=0)
                    p = torch.cat([_neg_pooled, _pooled], dim=0)
                    o = policy.peft_transformer(
                        hidden_states=lat_in,
                        timestep=ts_in,
                        encoder_hidden_states=e,
                        pooled_projections=p,
                        joint_attention_kwargs=None,
                        return_dict=False,
                    )[0]
                    uncond, cond = o.chunk(2, dim=0)
                    return uncond + float(guidance_scale) * (cond - uncond)

                pred = _checkpoint(_fn, x_t, ts, neg_emb, emb, neg_pooled, pooled)
            else:
                emb = enc["prompt_embeds"]
                pooled = enc["pooled"]

                def _fn(_x: torch.Tensor, _ts: torch.Tensor, _emb: torch.Tensor, _pooled: torch.Tensor) -> torch.Tensor:
                    return policy.peft_transformer(
                        hidden_states=_x,
                        timestep=_ts,
                        encoder_hidden_states=_emb,
                        pooled_projections=_pooled,
                        joint_attention_kwargs=None,
                        return_dict=False,
                    )[0]

                pred = _checkpoint(_fn, x_t, ts, emb, pooled)
        mse = torch.mean((pred.float() - target.float()) ** 2)
        mse_sum = mse_sum + mse
        mse_count = mse_count + 1.0

        free_tensors(x_t, x_next, target, pred, ts)

    mse_mean = mse_sum / torch.clamp(mse_count, min=1.0)
    logp = -mse_sum / (2.0 * sig2)
    if detach:
        return logp.detach(), mse_mean.detach()
    return logp, mse_mean


def compute_trajectory_kl_from_latents(
    policy: SD35Policy,
    *,
    prompt: str,
    latents_traj: List[torch.Tensor],
    timesteps: List[torch.Tensor],
    guidance_scale: float,
    sigma: float,
    old_lora_state: dict,
    detach: bool = True,
) -> torch.Tensor:
    """
    以高斯近似的 mean-only KL：
      KL ~= mean_t mean_pixels ( (mu_new - mu_old)^2 / (2*sigma^2) )
    """
    device = policy.device
    enc = policy.encode_prompt([prompt], guidance_scale=guidance_scale)
    sig2 = float(max(1e-8, float(sigma) ** 2))

    kl_sum = torch.zeros((), device=device, dtype=torch.float32)
    kl_count = torch.zeros((), device=device, dtype=torch.float32)

    cur = get_lora_state_dict(policy.peft_transformer)
    try:
        # ---- compute old preds once (no-grad) ----
        old_preds_cpu: List[torch.Tensor] = []
        with torch.no_grad():
            set_lora_state_dict(policy.peft_transformer, old_lora_state)
            for i in range(len(timesteps)):
                x_t = latents_traj[i].to(device=device, dtype=policy.dtype)
                ts = timesteps[i].to(device=device)
                if ts.ndim == 0:
                    ts = ts.view(1)
                ts = ts.expand(x_t.shape[0])
                pred_old = policy.predict_denoise(x_t, ts, enc, guidance_scale=guidance_scale)
                # store to CPU fp16 to keep memory bounded; will be moved back per-step for KL
                old_preds_cpu.append(pred_old.detach().to("cpu", dtype=torch.float16).contiguous())
                free_tensors(x_t, ts, pred_old)
            # restore new lora for grad path below
            set_lora_state_dict(policy.peft_transformer, cur)

        # ---- compute new preds and KL (grad only through new when detach=False) ----
        do_cfg = float(guidance_scale) > 1.0
        for i in range(len(timesteps)):
            x_t = latents_traj[i].to(device=device, dtype=policy.dtype)
            ts = timesteps[i].to(device=device)
            if ts.ndim == 0:
                ts = ts.view(1)
            ts = ts.expand(x_t.shape[0])

            if detach:
                with torch.no_grad():
                    pred_new = policy.predict_denoise(x_t, ts, enc, guidance_scale=guidance_scale)
            else:
                if do_cfg:
                    neg_emb = enc["neg_prompt_embeds"]
                    emb = enc["prompt_embeds"]
                    neg_pooled = enc["neg_pooled"]
                    pooled = enc["pooled"]

                    def _fn(
                        _x: torch.Tensor,
                        _ts: torch.Tensor,
                        _neg_emb: torch.Tensor,
                        _emb: torch.Tensor,
                        _neg_pooled: torch.Tensor,
                        _pooled: torch.Tensor,
                    ) -> torch.Tensor:
                        lat_in = torch.cat([_x, _x], dim=0)
                        ts_in = torch.cat([_ts, _ts], dim=0)
                        e = torch.cat([_neg_emb, _emb], dim=0)
                        p = torch.cat([_neg_pooled, _pooled], dim=0)
                        o = policy.peft_transformer(
                            hidden_states=lat_in,
                            timestep=ts_in,
                            encoder_hidden_states=e,
                            pooled_projections=p,
                            joint_attention_kwargs=None,
                            return_dict=False,
                        )[0]
                        uncond, cond = o.chunk(2, dim=0)
                        return uncond + float(guidance_scale) * (cond - uncond)

                    pred_new = _checkpoint(_fn, x_t, ts, neg_emb, emb, neg_pooled, pooled)
                else:
                    emb = enc["prompt_embeds"]
                    pooled = enc["pooled"]

                    def _fn(_x: torch.Tensor, _ts: torch.Tensor, _emb: torch.Tensor, _pooled: torch.Tensor) -> torch.Tensor:
                        return policy.peft_transformer(
                            hidden_states=_x,
                            timestep=_ts,
                            encoder_hidden_states=_emb,
                            pooled_projections=_pooled,
                            joint_attention_kwargs=None,
                            return_dict=False,
                        )[0]

                    pred_new = _checkpoint(_fn, x_t, ts, emb, pooled)

            pred_old = old_preds_cpu[i].to(device=device, dtype=pred_new.dtype)
            kl = torch.mean((pred_new.float() - pred_old.float()) ** 2) / (2.0 * sig2)
            kl_sum = kl_sum + kl
            kl_count = kl_count + 1.0

            free_tensors(x_t, ts, pred_new, pred_old, kl)
    finally:
        set_lora_state_dict(policy.peft_transformer, cur)

    out = kl_sum / torch.clamp(kl_count, min=1.0)
    return out.detach() if detach else out


def compute_logps_and_kl_from_latents(
    policy: SD35Policy,
    *,
    prompt: str,
    latents_traj: List[torch.Tensor],
    timesteps: List[torch.Tensor],
    guidance_scale: float,
    sigma: float,
    old_lora_state: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    一次性计算三项（避免重复 forward）：
    - logp_new（带 grad，用于 PPO ratio）
    - logp_old（no-grad）
    - KL_traj（grad 只通过 new）

    复用点：
    - encode_prompt 只做一次
    - old policy preds 只做一次（切换到 old lora -> 顺序跑 timesteps -> 缓存到 CPU fp16）
    - new policy preds 与 KL 共用同一次 pred_new
    """
    device = policy.device
    enc = policy.encode_prompt([prompt], guidance_scale=guidance_scale)
    sig2 = float(max(1e-8, float(sigma) ** 2))

    # ---- compute old preds once (no-grad) + old mse ----
    mse_old_sum = torch.zeros((), device=device, dtype=torch.float32)
    mse_old_cnt = torch.zeros((), device=device, dtype=torch.float32)
    old_preds_cpu: List[torch.Tensor] = []

    cur = get_lora_state_dict(policy.peft_transformer)
    try:
        with torch.no_grad():
            set_lora_state_dict(policy.peft_transformer, old_lora_state)
            for i in range(len(timesteps)):
                x_t = latents_traj[i].to(device=device, dtype=policy.dtype)
                x_next = latents_traj[i + 1].to(device=device, dtype=policy.dtype)
                target = (x_next - x_t).to(dtype=policy.dtype)

                ts = timesteps[i].to(device=device)
                if ts.ndim == 0:
                    ts = ts.view(1)
                ts = ts.expand(x_t.shape[0])

                pred_old = policy.predict_denoise(x_t, ts, enc, guidance_scale=guidance_scale)
                mse_old = torch.mean((pred_old.float() - target.float()) ** 2)
                mse_old_sum = mse_old_sum + mse_old
                mse_old_cnt = mse_old_cnt + 1.0

                old_preds_cpu.append(pred_old.detach().to("cpu", dtype=torch.float16).contiguous())
                free_tensors(x_t, x_next, target, ts, pred_old, mse_old)

            set_lora_state_dict(policy.peft_transformer, cur)

        # ---- compute new preds once (with grad) + new mse + KL ----
        mse_new_sum = torch.zeros((), device=device, dtype=torch.float32)
        mse_new_cnt = torch.zeros((), device=device, dtype=torch.float32)
        kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        kl_cnt = torch.zeros((), device=device, dtype=torch.float32)

        do_cfg = float(guidance_scale) > 1.0
        for i in range(len(timesteps)):
            x_t = latents_traj[i].to(device=device, dtype=policy.dtype)
            x_next = latents_traj[i + 1].to(device=device, dtype=policy.dtype)
            target = (x_next - x_t).to(dtype=policy.dtype)

            ts = timesteps[i].to(device=device)
            if ts.ndim == 0:
                ts = ts.view(1)
            ts = ts.expand(x_t.shape[0])

            # pred_new with checkpoint to avoid OOM
            if do_cfg:
                neg_emb = enc["neg_prompt_embeds"]
                emb = enc["prompt_embeds"]
                neg_pooled = enc["neg_pooled"]
                pooled = enc["pooled"]

                def _fn(
                    _x: torch.Tensor,
                    _ts: torch.Tensor,
                    _neg_emb: torch.Tensor,
                    _emb: torch.Tensor,
                    _neg_pooled: torch.Tensor,
                    _pooled: torch.Tensor,
                ) -> torch.Tensor:
                    lat_in = torch.cat([_x, _x], dim=0)
                    ts_in = torch.cat([_ts, _ts], dim=0)
                    e = torch.cat([_neg_emb, _emb], dim=0)
                    p = torch.cat([_neg_pooled, _pooled], dim=0)
                    o = policy.peft_transformer(
                        hidden_states=lat_in,
                        timestep=ts_in,
                        encoder_hidden_states=e,
                        pooled_projections=p,
                        joint_attention_kwargs=None,
                        return_dict=False,
                    )[0]
                    uncond, cond = o.chunk(2, dim=0)
                    return uncond + float(guidance_scale) * (cond - uncond)

                pred_new = _checkpoint(_fn, x_t, ts, neg_emb, emb, neg_pooled, pooled)
            else:
                emb = enc["prompt_embeds"]
                pooled = enc["pooled"]

                def _fn(_x: torch.Tensor, _ts: torch.Tensor, _emb: torch.Tensor, _pooled: torch.Tensor) -> torch.Tensor:
                    return policy.peft_transformer(
                        hidden_states=_x,
                        timestep=_ts,
                        encoder_hidden_states=_emb,
                        pooled_projections=_pooled,
                        joint_attention_kwargs=None,
                        return_dict=False,
                    )[0]

                pred_new = _checkpoint(_fn, x_t, ts, emb, pooled)

            mse_new = torch.mean((pred_new.float() - target.float()) ** 2)
            mse_new_sum = mse_new_sum + mse_new
            mse_new_cnt = mse_new_cnt + 1.0

            pred_old = old_preds_cpu[i].to(device=device, dtype=pred_new.dtype)
            kl = torch.mean((pred_new.float() - pred_old.float()) ** 2) / (2.0 * sig2)
            kl_sum = kl_sum + kl
            kl_cnt = kl_cnt + 1.0

            free_tensors(x_t, x_next, target, ts, pred_new, pred_old, mse_new, kl)

    finally:
        set_lora_state_dict(policy.peft_transformer, cur)

    logp_new = -mse_new_sum / (2.0 * sig2)
    logp_old = -mse_old_sum / (2.0 * sig2)
    kl_out = kl_sum / torch.clamp(kl_cnt, min=1.0)
    # Fail fast on non-finite scalars. This prevents silent NaN propagation into ratio/loss
    # which would corrupt PEFT weights and saved checkpoints.
    for name, x in (
        ("mse_old_sum", mse_old_sum),
        ("mse_new_sum", mse_new_sum),
        ("kl_sum", kl_sum),
        ("logp_new", logp_new),
        ("logp_old", logp_old),
        ("kl_out", kl_out),
    ):
        if not torch.isfinite(x).all():
            v = float(x.detach().to(dtype=torch.float32).cpu().item())
            raise RuntimeError(f"non-finite {name}: {v}")
    return logp_new, logp_old.detach(), kl_out

