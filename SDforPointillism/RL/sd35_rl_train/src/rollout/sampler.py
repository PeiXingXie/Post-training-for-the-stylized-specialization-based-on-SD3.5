from __future__ import annotations

import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch


@dataclass
class Trajectory:
    latents: List[torch.Tensor]  # length = steps+1, CPU tensors
    timesteps: List[torch.Tensor]  # length = steps, CPU tensors (scalar)


def _images_pt_to_pil(images: torch.Tensor) -> List[Any]:
    """
    Convert diffusers `output_type="pt"` images to a list of PIL images.
    Also sanitize NaN/Inf to avoid runtime warnings in diffusers postprocess.
    """
    if not isinstance(images, torch.Tensor):
        raise TypeError(f"images must be torch.Tensor, got {type(images)}")

    x = images.detach()
    # diffusers typically returns float in [0,1], shape [B,H,W,C] (C=3) or sometimes [B,C,H,W]
    x = x.to(dtype=torch.float32)
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    x = (x * 255.0).round().to(dtype=torch.uint8).cpu()

    if x.ndim != 4:
        raise RuntimeError(f"unexpected images tensor ndim={x.ndim}, shape={tuple(x.shape)}")

    if x.shape[-1] == 3:
        arr = x.numpy()  # [B,H,W,3]
    elif x.shape[1] == 3:
        arr = x.permute(0, 2, 3, 1).numpy()  # [B,H,W,3]
    else:
        raise RuntimeError(f"unexpected images tensor shape={tuple(x.shape)} (cannot find channel dim)")

    from PIL import Image

    return [Image.fromarray(a) for a in arr]


def _supports_kw(fn, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
        return name in sig.parameters
    except Exception:
        return False


def generate_with_trajectory(
    pipe: Any,
    *,
    prompt: str,
    generator: torch.Generator,
    num_inference_steps: int,
    guidance_scale: float,
    height: int,
    width: int,
    max_sequence_length: int,
) -> tuple[Any, Trajectory]:
    """
    使用 diffusers pipeline 的 callback 机制抓取每步 latents。
    - 若当前 diffusers 版本不支持相关 callback 参数，则抛错（避免 silent mismatch）
    """
    latents_cpu: List[torch.Tensor] = []
    timesteps_cpu: List[torch.Tensor] = []

    def _on_step_end(*args, **kwargs):
        """
        diffusers 不同版本/不同 pipeline 的 callback 形参不稳定。
        兼容两类常见调用：
        1) callback_on_step_end(pipeline, step, timestep, callback_kwargs)
           - callback_kwargs 是 dict，通常包含 {"latents": ...}
        2) 旧式 callback(step, timestep, latents) 或 kwargs 直接给出 latents/timestep
        """
        cb_kwargs = None
        if args and isinstance(args[-1], dict):
            cb_kwargs = args[-1]

        # latents: prefer callback_kwargs["latents"]
        lat = None
        if isinstance(cb_kwargs, dict):
            lat = cb_kwargs.get("latents", None)
            # some pipelines may use different key names
            if lat is None:
                lat = cb_kwargs.get("latent_model_input", None)
        if lat is None:
            lat = kwargs.get("latents", None)

        # timestep: prefer explicit arg[2] (pipeline, i, t, cb_kwargs)
        ts = kwargs.get("timestep", None)
        if ts is None and len(args) >= 3 and isinstance(args[2], torch.Tensor) and args[2].ndim == 0:
            ts = args[2]
        if ts is None and isinstance(cb_kwargs, dict):
            ts = cb_kwargs.get("timestep", None)

        if lat is None:
            # some versions pass as last positional
            if args:
                for a in reversed(args):
                    if isinstance(a, torch.Tensor) and a.ndim >= 4:
                        lat = a
                        break
        if ts is None:
            if args:
                for a in args:
                    if isinstance(a, torch.Tensor) and a.ndim == 0:
                        ts = a
                        break
        if lat is None:
            raise RuntimeError("callback did not receive latents; cannot record trajectory")
        # store CPU fp16 snapshot
        latents_cpu.append(lat.detach().to("cpu", dtype=torch.float16).contiguous())
        if ts is None:
            timesteps_cpu.append(torch.tensor(0, dtype=torch.float32))
        else:
            timesteps_cpu.append(ts.detach().to("cpu").reshape(()))

        # For diffusers callback_on_step_end, the return value must be a dict of tensors
        # (so the pipeline can optionally update latents, etc.). Returning None will crash
        # when the pipeline tries to `.pop()` from callback outputs.
        if isinstance(cb_kwargs, dict):
            return cb_kwargs
        if kwargs:
            return kwargs
        return {}

    call = pipe.__call__
    kwargs: Dict[str, Any] = dict(
        prompt=prompt,
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        generator=generator,
        height=int(height),
        width=int(width),
        max_sequence_length=int(max_sequence_length),
        # Avoid diffusers' PIL postprocess warnings by taking control of conversion.
        output_type="pt",
    )

    # 尝试使用新式 callback_on_step_end
    if _supports_kw(call, "callback_on_step_end"):
        kwargs["callback_on_step_end"] = _on_step_end
        if _supports_kw(call, "callback_on_step_end_tensor_inputs"):
            kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
    elif _supports_kw(call, "callback"):
        # 旧式 callback(step, timestep, latents)
        def _cb(step: int, timestep: int, latents: torch.Tensor):
            _on_step_end(step=step, timestep=torch.tensor(timestep), latents=latents)

        kwargs["callback"] = _cb
        kwargs["callback_steps"] = 1
    else:
        raise RuntimeError("diffusers pipeline does not support callbacks; cannot record trajectory")

    # 记录初始 latents：依赖 callback 可能只在 step_end 才触发，所以我们用 pipe 的内部 latents 不可得。
    # 简化：把第一步回调拿到的 latents 作为 x_0，并在末尾补齐 x_T（最后一步回调 latents 即 x_T）。
    out = pipe(**kwargs)
    try:
        imgs = getattr(out, "images", None)
        if isinstance(imgs, torch.Tensor):
            pil_list = _images_pt_to_pil(imgs)
            try:
                out.images = pil_list
            except Exception:
                out = SimpleNamespace(images=pil_list)
    except Exception:
        # Keep training/rollout robust: image conversion issues should surface later via save/reward.
        pass

    if not latents_cpu:
        raise RuntimeError("no latents captured from callback")

    # diffusers 回调通常每步一次：latents_cpu 长度 = steps
    # 这里构造 steps+1：用第一步前的近似 x0=latents[0]，并在末尾重复最后一步作为 x_T
    latents_traj = [latents_cpu[0]] + latents_cpu
    timesteps = timesteps_cpu[: int(num_inference_steps)]

    if len(timesteps) != int(num_inference_steps):
        # 宽松处理：按捕获长度裁剪
        timesteps = timesteps[: len(latents_cpu)]

    traj = Trajectory(latents=latents_traj, timesteps=timesteps)
    return out, traj


def generate_with_trajectory_batch(
    pipe: Any,
    *,
    prompt: str,
    generators: List[torch.Generator],
    num_inference_steps: int,
    guidance_scale: float,
    height: int,
    width: int,
    max_sequence_length: int,
) -> tuple[Any, List[Trajectory]]:
    """
    一次调用 pipeline 生成多张图（num_images_per_prompt = batch），并抓取每步 latents。

    说明：
    - diffusers 支持 generator 为 List[torch.Generator]（长度 = batch），保证每张图 seed 可控。
    - callback 捕获到的 latents 是 [B,C,H,W]；这里会按样本拆分成 B 条 Trajectory。
    """
    if not generators:
        raise ValueError("generators must be non-empty")

    batch = int(len(generators))
    latents_cpu_steps: List[torch.Tensor] = []  # each: [B,C,H,W] on CPU fp16
    timesteps_cpu: List[torch.Tensor] = []

    def _on_step_end(*args, **kwargs):
        cb_kwargs = None
        if args and isinstance(args[-1], dict):
            cb_kwargs = args[-1]

        lat = None
        if isinstance(cb_kwargs, dict):
            lat = cb_kwargs.get("latents", None)
            if lat is None:
                lat = cb_kwargs.get("latent_model_input", None)
        if lat is None:
            lat = kwargs.get("latents", None)

        ts = kwargs.get("timestep", None)
        if ts is None and len(args) >= 3 and isinstance(args[2], torch.Tensor) and args[2].ndim == 0:
            ts = args[2]
        if ts is None and isinstance(cb_kwargs, dict):
            ts = cb_kwargs.get("timestep", None)

        if lat is None:
            if args:
                for a in reversed(args):
                    if isinstance(a, torch.Tensor) and a.ndim >= 4:
                        lat = a
                        break
        if ts is None:
            if args:
                for a in args:
                    if isinstance(a, torch.Tensor) and a.ndim == 0:
                        ts = a
                        break
        if lat is None:
            raise RuntimeError("callback did not receive latents; cannot record trajectory")

        # Expect batched latents [B,C,H,W]; still accept batch=1.
        if not (isinstance(lat, torch.Tensor) and lat.ndim >= 4):
            raise RuntimeError(f"unexpected latents shape/type: {type(lat)}")

        lat_cpu = lat.detach().to("cpu", dtype=torch.float16).contiguous()
        if lat_cpu.shape[0] != batch:
            # Be permissive: some pipelines may expand internally; still try to proceed if >=batch.
            if lat_cpu.shape[0] < batch:
                raise RuntimeError(f"latents batch {lat_cpu.shape[0]} < generators batch {batch}")
            lat_cpu = lat_cpu[:batch]

        latents_cpu_steps.append(lat_cpu)
        if ts is None:
            timesteps_cpu.append(torch.tensor(0, dtype=torch.float32))
        else:
            timesteps_cpu.append(ts.detach().to("cpu").reshape(()))

        if isinstance(cb_kwargs, dict):
            return cb_kwargs
        if kwargs:
            return kwargs
        return {}

    call = pipe.__call__
    kwargs: Dict[str, Any] = dict(
        prompt=prompt,
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        generator=generators,
        num_images_per_prompt=int(batch),
        height=int(height),
        width=int(width),
        max_sequence_length=int(max_sequence_length),
        output_type="pt",
    )

    if _supports_kw(call, "callback_on_step_end"):
        kwargs["callback_on_step_end"] = _on_step_end
        if _supports_kw(call, "callback_on_step_end_tensor_inputs"):
            kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
    elif _supports_kw(call, "callback"):
        # Old-style callback signature doesn't reliably support per-image generator lists.
        raise RuntimeError("batch rollout requires callback_on_step_end support in this diffusers version")
    else:
        raise RuntimeError("diffusers pipeline does not support callbacks; cannot record trajectory")

    out = pipe(**kwargs)
    try:
        imgs = getattr(out, "images", None)
        if isinstance(imgs, torch.Tensor):
            pil_list = _images_pt_to_pil(imgs)
            try:
                out.images = pil_list
            except Exception:
                out = SimpleNamespace(images=pil_list)
    except Exception:
        pass

    if not latents_cpu_steps:
        raise RuntimeError("no latents captured from callback")

    timesteps = timesteps_cpu[: int(num_inference_steps)]
    if len(timesteps) != int(num_inference_steps):
        timesteps = timesteps[: len(latents_cpu_steps)]

    # Build per-sample trajectories (keep 4D tensors [1,C,H,W] to match single-sample path)
    trajs: List[Trajectory] = []
    for i in range(batch):
        lat0 = latents_cpu_steps[0][i : i + 1]
        latents_traj = [lat0] + [x[i : i + 1] for x in latents_cpu_steps]
        trajs.append(Trajectory(latents=latents_traj, timesteps=timesteps))

    return out, trajs

