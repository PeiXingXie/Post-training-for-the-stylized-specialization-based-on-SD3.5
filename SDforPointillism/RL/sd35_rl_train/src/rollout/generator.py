from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..config import TrainConfig
from ..utils.memory import free_tensors
from .sampler import Trajectory, generate_with_trajectory, generate_with_trajectory_batch


@dataclass
class RolloutSample:
    prompt_id: str
    prompt: str
    seed: int
    image_path: str
    trajectory_path: str
    metadata: Dict[str, Any]
    # Optional in-memory trajectory for same-step training (avoid save->immediate-load).
    # Stored on CPU as fp16 snapshots (see sampler.py).
    latents_traj: Optional[List[torch.Tensor]] = None
    timesteps: Optional[List[torch.Tensor]] = None


def _save_trajectory(path: Path, traj: Trajectory, *, extra: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": traj.latents,
            "timesteps": traj.timesteps,
            **extra,
        },
        str(path),
    )


class RolloutGenerator:
    def __init__(self, cfg: TrainConfig, *, policy, device: torch.device):
        self.cfg = cfg
        self.policy = policy
        self.device = device

    def generate_group(
        self,
        *,
        prompt_id: str,
        prompt: str,
        seeds: List[int],
        out_dir: Path,
        traj_dir: Path,
    ) -> List[RolloutSample]:
        """
        对一个 prompt 用 old policy 生成 G 张图，并为每张图落盘 trajectory。
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        traj_dir.mkdir(parents=True, exist_ok=True)

        samples: List[RolloutSample] = []
        seed_bs = max(1, int(getattr(self.cfg, "rollout_seed_batch_size", 1)))
        seed_bs = min(seed_bs, len(seeds)) if seeds else seed_bs

        for j in range(0, len(seeds), seed_bs):
            chunk = seeds[j : j + seed_bs]
            if not chunk:
                continue

            rollout_gs = float(getattr(self.cfg, "rollout_gs", float(self.cfg.guidance_scale)))

            # batch path: one pipeline call for multiple seeds (num_images_per_prompt = len(chunk))
            if len(chunk) > 1:
                gens = [torch.Generator(device=self.device).manual_seed(int(s)) for s in chunk]
                with torch.inference_mode():
                    out, trajs = generate_with_trajectory_batch(
                        self.policy.pipe,
                        prompt=prompt,
                        generators=gens,
                        num_inference_steps=int(self.cfg.num_inference_steps),
                        guidance_scale=rollout_gs,
                        height=int(self.cfg.height),
                        width=int(self.cfg.width),
                        max_sequence_length=int(self.cfg.max_sequence_length),
                    )

                for seed, image, traj in zip(chunk, out.images, trajs):
                    img_path = out_dir / f"{prompt_id}_{int(seed)}.png"
                    traj_path = traj_dir / f"{prompt_id}_{int(seed)}.pt"
                    image.save(str(img_path))

                    if bool(self.cfg.save_trajectory_latents):
                        timestep_seq = [float(t.item()) for t in traj.timesteps]
                        latent_shape = list(traj.latents[0].shape) if traj.latents else []
                        _save_trajectory(
                            traj_path,
                            traj,
                            extra={
                                "prompt_id": prompt_id,
                                "prompt": prompt,
                                "seed": int(seed),
                                "num_inference_steps": int(self.cfg.num_inference_steps),
                                "guidance_scale": float(rollout_gs),
                                "height": int(self.cfg.height),
                                "width": int(self.cfg.width),
                                "scheduler_name": str(self.cfg.scheduler_name),
                                "timestep_seq": timestep_seq,
                                "latent_shape": latent_shape,
                            },
                        )

                    meta = {
                        "scheduler": str(self.cfg.scheduler_name),
                        "guidance_scale": float(rollout_gs),
                        "num_inference_steps": int(self.cfg.num_inference_steps),
                        "height": int(self.cfg.height),
                        "width": int(self.cfg.width),
                        "timestep_seq": [float(t.item()) for t in traj.timesteps],
                        "latent_shape": list(traj.latents[0].shape) if traj.latents else [],
                    }
                    samples.append(
                        RolloutSample(
                            prompt_id=prompt_id,
                            prompt=prompt,
                            seed=int(seed),
                            image_path=str(img_path),
                            trajectory_path=str(traj_path) if bool(self.cfg.save_trajectory_latents) else "",
                            metadata=meta,
                            latents_traj=list(traj.latents) if traj.latents else [],
                            timesteps=list(traj.timesteps) if traj.timesteps else [],
                        )
                    )

                free_tensors(out)
                continue

            # fallback single-image path (keeps compatibility with older diffusers callback API)
            seed = int(chunk[0])
            img_path = out_dir / f"{prompt_id}_{int(seed)}.png"
            traj_path = traj_dir / f"{prompt_id}_{int(seed)}.pt"
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            with torch.inference_mode():
                out, traj = generate_with_trajectory(
                    self.policy.pipe,
                    prompt=prompt,
                    generator=gen,
                    num_inference_steps=int(self.cfg.num_inference_steps),
                    guidance_scale=rollout_gs,
                    height=int(self.cfg.height),
                    width=int(self.cfg.width),
                    max_sequence_length=int(self.cfg.max_sequence_length),
                )

            image = out.images[0]
            image.save(str(img_path))
            if bool(self.cfg.save_trajectory_latents):
                timestep_seq = [float(t.item()) for t in traj.timesteps]
                latent_shape = list(traj.latents[0].shape) if traj.latents else []
                _save_trajectory(
                    traj_path,
                    traj,
                    extra={
                        "prompt_id": prompt_id,
                        "prompt": prompt,
                        "seed": int(seed),
                        "num_inference_steps": int(self.cfg.num_inference_steps),
                        "guidance_scale": float(rollout_gs),
                        "height": int(self.cfg.height),
                        "width": int(self.cfg.width),
                        "scheduler_name": str(self.cfg.scheduler_name),
                        "timestep_seq": timestep_seq,
                        "latent_shape": latent_shape,
                    },
                )

            meta = {
                "scheduler": str(self.cfg.scheduler_name),
                "guidance_scale": float(rollout_gs),
                "num_inference_steps": int(self.cfg.num_inference_steps),
                "height": int(self.cfg.height),
                "width": int(self.cfg.width),
                "timestep_seq": [float(t.item()) for t in traj.timesteps],
                "latent_shape": list(traj.latents[0].shape) if traj.latents else [],
            }
            samples.append(
                RolloutSample(
                    prompt_id=prompt_id,
                    prompt=prompt,
                    seed=int(seed),
                    image_path=str(img_path),
                    trajectory_path=str(traj_path) if bool(self.cfg.save_trajectory_latents) else "",
                    metadata=meta,
                    latents_traj=list(traj.latents) if traj.latents else [],
                    timesteps=list(traj.timesteps) if traj.timesteps else [],
                )
            )
            free_tensors(out)

        return samples

