from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from ..models.sd35_policy import SD35Policy, compute_logps_and_kl_from_latents


@dataclass(frozen=True)
class LossOut:
    policy_loss: torch.Tensor
    kl_loss: torch.Tensor
    total_loss: torch.Tensor
    ratio: torch.Tensor
    logp_new: torch.Tensor
    logp_old: torch.Tensor


class NonFiniteLossError(RuntimeError):
    pass


def _ensure_finite_scalar(name: str, x: torch.Tensor) -> None:
    """
    Validate a scalar tensor is finite. We keep this strict because once NaN/Inf
    enters the backward graph it will quickly corrupt PEFT weights and checkpoints.
    """
    if not isinstance(x, torch.Tensor):
        raise NonFiniteLossError(f"{name} is not a tensor: {type(x)}")
    if x.numel() != 1:
        raise NonFiniteLossError(f"{name} must be scalar, got shape={tuple(x.shape)}")
    if not torch.isfinite(x).all():
        v = float(x.detach().to(dtype=torch.float32).cpu().item())
        raise NonFiniteLossError(f"non-finite {name}: {v}")


def compute_losses_for_sample(
    policy: SD35Policy,
    *,
    prompt: str,
    latents_traj: List[torch.Tensor],
    timesteps: List[torch.Tensor],
    guidance_scale: float,
    old_lora_state: dict,
    advantage: float,
    clip_eps: float,
    beta_kl: float,
    log_surrogate_sigma: float,
) -> LossOut:
    """
    单样本 PPO-style diffusion surrogate objective：
      r = exp(logp_new - logp_old)
      L_pi = -min(r*A, clip(r)*A)
      L = L_pi + beta_kl * KL_traj
    """
    logp_new, logp_old, kl = compute_logps_and_kl_from_latents(
        policy,
        prompt=prompt,
        latents_traj=latents_traj,
        timesteps=timesteps,
        guidance_scale=guidance_scale,
        sigma=float(log_surrogate_sigma),
        old_lora_state=old_lora_state,
    )

    _ensure_finite_scalar("logp_new", logp_new)
    _ensure_finite_scalar("logp_old", logp_old)
    _ensure_finite_scalar("kl", kl)

    # exp overflow guard:
    # diff can be large (or NaN if upstream is unstable). Clamping keeps ratio finite and
    # avoids immediate NaN corruption while still preserving PPO behavior for reasonable ranges.
    diff = logp_new - logp_old
    _ensure_finite_scalar("logp_diff", diff)
    diff = diff.clamp(min=-20.0, max=20.0)
    ratio = torch.exp(diff)
    _ensure_finite_scalar("ratio", ratio)
    a = torch.tensor(float(advantage), device=ratio.device, dtype=ratio.dtype)
    unclipped = ratio * a
    clipped = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * a
    policy_loss = -torch.minimum(unclipped, clipped)

    total = policy_loss + float(beta_kl) * kl
    _ensure_finite_scalar("policy_loss", policy_loss)
    _ensure_finite_scalar("total_loss", total)
    return LossOut(
        policy_loss=policy_loss,
        kl_loss=kl,
        total_loss=total,
        ratio=ratio.detach(),
        logp_new=logp_new.detach(),
        logp_old=logp_old.detach(),
    )

