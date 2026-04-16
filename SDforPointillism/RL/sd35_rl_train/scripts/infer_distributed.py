from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
import types

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _as_path(p: str) -> Path:
    return Path(p).expanduser().resolve()


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    return obj if isinstance(obj, dict) else {}


def _split_csv(s: str) -> List[str]:
    xs = [x.strip() for x in (s or "").split(",")]
    return [x for x in xs if x]


def _dtype_from_mp(mp: str):
    import torch

    m = (mp or "bf16").lower()
    if m == "bf16":
        return torch.bfloat16
    if m == "fp16":
        return torch.float16
    if m == "fp32" or m == "no":
        return torch.float32
    raise ValueError(f"Unsupported mixed_precision: {mp}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Distributed inference (data-parallel sharding) for SD3.5.\n"
            "Supports: base model only / PEFT adapter dir (OFT/LoRA) / RL checkpoint (peft state + init adapter)."
        )
    )
    p.add_argument(
        "--config",
        type=str,
        default=str((_ROOT / "configs" / "default.yaml").resolve()),
        help="Optional YAML config to provide defaults (e.g. base_model_path). CLI args override.",
    )
    p.add_argument("--prompts_path", type=str, required=True, help="CSV/TSV/JSONL prompt file (id/prompt/raw_caption).")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to write images/manifests.")

    # model sources
    p.add_argument("--base_model_path", type=str, default="", help="Diffusers SD3.5 model dir. Optional if --rl_checkpoint_dir provides snapshot.")
    p.add_argument("--peft_adapter_dir", type=str, default="", help="PEFT adapter directory (OFT/LoRA), loaded via PeftModel.from_pretrained().")
    p.add_argument(
        "--rl_checkpoint_dir",
        type=str,
        default="",
        help="RL checkpoint dir (e.g. outputs/run_x/checkpoints/step_000010). Will load lora_state.pt and snapshot init_adapter_path.",
    )

    # generation
    p.add_argument("--num_inference_steps", type=int, default=40)
    p.add_argument("--guidance_scale", type=float, default=4.5)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--max_sequence_length", type=int, default=512)
    p.add_argument("--num_images_per_prompt", type=int, default=1, help="How many images (seeds) per prompt id.")
    p.add_argument("--seed", type=int, default=1234, help="Base seed for deterministic per-id seeds.")
    p.add_argument("--seed_list", type=str, default="", help="Optional explicit seeds, comma-separated. Overrides --seed/--num_images_per_prompt.")

    # runtime
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32", "no"])
    p.add_argument("--use_safetensors", type=str, default="true", choices=["true", "false"])
    p.add_argument("--enable_xformers", type=str, default="true", choices=["true", "false"])
    p.add_argument("--save_manifest", type=str, default="true", choices=["true", "false"])
    p.add_argument("--overwrite", type=str, default="false", choices=["true", "false"])
    p.add_argument("--log_every", type=int, default=10, help="Progress log frequency (in prompts). rank0 only.")
    p.add_argument("--log_every_sec", type=float, default=20.0, help="Minimum seconds between progress logs (rank0).")
    return p


def _bool(s: str) -> bool:
    return str(s).strip().lower() == "true"


def _now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _fmt_sec(sec: float) -> str:
    s = max(0.0, float(sec))
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        m = int(s // 60)
        r = s - 60 * m
        return f"{m}m{r:04.1f}s"
    h = int(s // 3600)
    rem = s - 3600 * h
    m = int(rem // 60)
    return f"{h}h{m:02d}m"


def _make_seeds_for_item(base_seed: int, prompt_index: int, n: int) -> List[int]:
    # Seed policy (user expectation):
    # - `--seed` specifies the seed(s) to use for *every* prompt, not only the first item.
    # - When num_images_per_prompt = N and seed_list is empty:
    #     seeds = [seed, seed+1, ..., seed+N-1] for every prompt.
    # This is deterministic and makes cross-prompt comparisons easier.
    b = int(base_seed)
    return [b + i for i in range(int(n))]


def _load_rl_checkpoint_state(ckpt_dir: Path) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    """
    Returns:
    - ckpt_dir
    - snapshot config dict (may be empty)
    - peft_state (loaded from lora_state.pt)
    """
    ckpt_dir = ckpt_dir.expanduser().resolve()
    lora_p = ckpt_dir / "lora_state.pt"
    if not lora_p.exists():
        raise FileNotFoundError(f"RL checkpoint missing lora_state.pt: {lora_p}")
    snap = _read_yaml(ckpt_dir / "config_snapshot.yaml")
    import torch

    peft_state = torch.load(str(lora_p), map_location="cpu")
    if not isinstance(peft_state, dict):
        raise ValueError(f"Bad lora_state.pt type: {type(peft_state)}")
    return ckpt_dir, snap, peft_state


def _apply_peft_adapter_dir(pipe, adapter_dir: str) -> Any:
    from peft import PeftModel

    peft_transformer = PeftModel.from_pretrained(pipe.transformer, str(adapter_dir), is_trainable=False)
    pipe.transformer = peft_transformer
    return peft_transformer


def _apply_rl_checkpoint(pipe, *, ckpt_dir: Path, snapshot: Dict[str, Any], peft_state: Dict[str, Any], init_adapter_override: str = "") -> None:
    """
    RL checkpoint format in this project:
    - The *structure* comes from init_adapter_path (OFT/LoRA PEFT dir).
    - The *weights* are saved as lora_state.pt (PEFT state dict).
    """
    init_adapter = str(init_adapter_override or "").strip()
    if not init_adapter:
        init_adapter = str(snapshot.get("init_adapter_path") or "").strip()
    if not init_adapter:
        raise ValueError(
            "RL checkpoint inference requires init_adapter_path (PEFT dir) to define adapter structure. "
            f"Not found in snapshot: {ckpt_dir / 'config_snapshot.yaml'}; you may pass --peft_adapter_dir explicitly."
        )

    from src.models.lora import set_lora_state_dict

    peft_transformer = _apply_peft_adapter_dir(pipe, init_adapter)
    set_lora_state_dict(peft_transformer, peft_state)
    pipe.transformer = peft_transformer


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_argparser().parse_args()

    cfg_defaults = _read_yaml(_as_path(str(args.config))) if str(getattr(args, "config", "")).strip() else {}

    t0 = time.perf_counter()
    out_root = _as_path(args.output_dir)
    samples_dir = out_root / "samples" / "infer"
    manifest_dir = out_root / "manifests"
    samples_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from accelerate import Accelerator
    from diffusers import StableDiffusion3Pipeline

    accelerator = Accelerator(mixed_precision=str(args.mixed_precision).lower() if str(args.mixed_precision).lower() != "fp32" else "no")
    rank = int(accelerator.process_index)
    world = int(accelerator.num_processes)
    device = accelerator.device

    if accelerator.is_main_process:
        print(f"{_now_ts()} | INFO | infer | start: world={world} mixed_precision={args.mixed_precision}", flush=True)

    # load prompts
    from src.data.prompt_dataset import PromptDataset

    ds = PromptDataset.from_path(str(args.prompts_path))
    total_prompts = int(len(ds.items))
    if accelerator.is_main_process:
        print(f"{_now_ts()} | INFO | infer | prompts={total_prompts} output_dir={out_root}", flush=True)

    # resolve model inputs
    base_model_path = str(args.base_model_path or "").strip()
    peft_adapter_dir = str(args.peft_adapter_dir or "").strip()
    rl_ckpt = str(args.rl_checkpoint_dir or "").strip()
    snapshot: Dict[str, Any] = {}
    peft_state: Optional[Dict[str, Any]] = None
    ckpt_dir: Optional[Path] = None

    if rl_ckpt:
        ckpt_dir, snapshot, peft_state = _load_rl_checkpoint_state(_as_path(rl_ckpt))
        if not base_model_path:
            base_model_path = str(snapshot.get("base_model_path") or "").strip()

    # Fall back to YAML config (for base model inference without adapters).
    if not base_model_path:
        base_model_path = str(cfg_defaults.get("base_model_path") or "").strip()

    if not base_model_path:
        raise ValueError(
            "base_model_path is required. "
            "Please pass --base_model_path /abs/path/to/sd35, or provide --rl_checkpoint_dir with snapshot, "
            "or set base_model_path in --config YAML."
        )

    dtype = _dtype_from_mp(str(args.mixed_precision))

    t_load0 = time.perf_counter()
    pipe = StableDiffusion3Pipeline.from_pretrained(
        base_model_path,
        torch_dtype=dtype,
        use_safetensors=_bool(args.use_safetensors),
    )
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    t_load1 = time.perf_counter()
    if accelerator.is_main_process:
        print(f"{_now_ts()} | INFO | infer | model loaded (took {_fmt_sec(t_load1 - t_load0)})", flush=True)

    # VAE decode dtype safety:
    # Some diffusers versions do not cast `latents` to `vae.dtype` before decode,
    # which can crash conv2d with "input dtype != bias dtype" (e.g. bf16 input vs fp32 bias).
    # We upcast VAE to fp32 for stability and also force-align decode input dtype.
    try:
        if hasattr(pipe, "upcast_vae"):
            pipe.upcast_vae()
        else:
            pipe.vae.to(dtype=torch.float32)
    except Exception:
        pass
    try:
        _orig_decode = pipe.vae.decode

        def _decode_with_dtype(self, z, *args, **kwargs):
            import torch as _torch

            if isinstance(z, _torch.Tensor):
                z = z.to(device=device, dtype=self.dtype)
            return _orig_decode(z, *args, **kwargs)

        pipe.vae.decode = types.MethodType(_decode_with_dtype, pipe.vae)
    except Exception:
        pass

    if _bool(args.enable_xformers):
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

    # apply adapter mode
    mode = "base"
    t_ad0 = time.perf_counter()
    if rl_ckpt:
        mode = "rl_checkpoint"
        _apply_rl_checkpoint(pipe, ckpt_dir=ckpt_dir, snapshot=snapshot, peft_state=peft_state, init_adapter_override=peft_adapter_dir)
    elif peft_adapter_dir:
        mode = "peft_dir"
        _apply_peft_adapter_dir(pipe, peft_adapter_dir)
    t_ad1 = time.perf_counter()
    if accelerator.is_main_process:
        print(f"{_now_ts()} | INFO | infer | mode={mode} adapter_apply={_fmt_sec(t_ad1 - t_ad0)}", flush=True)

    # seeds
    explicit_seeds = _split_csv(str(args.seed_list))
    seed_list: Optional[List[int]] = None
    if explicit_seeds:
        seed_list = [int(s) for s in explicit_seeds]

    # each rank writes its own manifest (then merged by rank0)
    save_manifest = _bool(args.save_manifest)
    man_path = manifest_dir / f"infer_rank{rank}.jsonl"
    if save_manifest and _bool(args.overwrite) and man_path.exists():
        man_path.unlink()

    def _append_manifest(rows: Iterable[Dict[str, Any]]) -> None:
        if not save_manifest:
            return
        with man_path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log_every = max(1, int(getattr(args, "log_every", 10)))
    log_every_sec = float(getattr(args, "log_every_sec", 20.0))
    last_log_t = time.perf_counter()
    local_done = 0
    local_images = 0
    local_gen_sec = 0.0
    local_skipped = 0

    # shard size for this rank (mod sharding by prompt index)
    base_n = total_prompts // world
    rem = total_prompts % world
    shard_total = int(base_n + (1 if rank < rem else 0))

    # infer loop (data-parallel sharding by prompt index)
    for i, item in enumerate(ds.items):
        if (i % world) != rank:
            continue
        pid = str(item.prompt_id)
        prompt = str(item.prompt)

        seeds = seed_list if seed_list is not None else _make_seeds_for_item(int(args.seed), i, int(args.num_images_per_prompt))
        gens = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]

        # If all target images already exist and overwrite=false, skip generation to save time.
        if not _bool(args.overwrite):
            all_exist = True
            for s in seeds:
                if not (samples_dir / f"{pid}_{int(s)}.png").exists():
                    all_exist = False
                    break
            if all_exist:
                local_done += 1
                local_skipped += 1
                if accelerator.is_main_process:
                    tnow = time.perf_counter()
                    if (local_done % log_every == 0) or ((tnow - last_log_t) >= log_every_sec):
                        elapsed = time.perf_counter() - t0
                        per_prompt = (local_gen_sec / max(1, local_done - local_skipped)) if (local_done - local_skipped) > 0 else 0.0
                        remaining = max(0, shard_total - local_done)
                        eta = per_prompt * remaining
                        print(
                            f"{_now_ts()} | INFO | infer | progress(rank0 shard) prompts={local_done}/{shard_total} "
                            f"saved_images={local_images} skipped={local_skipped} elapsed={_fmt_sec(elapsed)} "
                            f"eta~{_fmt_sec(eta)} gen_sec/prompt~{per_prompt:.2f}",
                            flush=True,
                        )
                        last_log_t = tnow
                continue

        # generate
        tg0 = time.perf_counter()
        with torch.inference_mode():
            out = pipe(
                prompt=prompt,
                num_inference_steps=int(args.num_inference_steps),
                guidance_scale=float(args.guidance_scale),
                height=int(args.height),
                width=int(args.width),
                max_sequence_length=int(args.max_sequence_length),
                generator=gens if len(gens) > 1 else gens[0],
                num_images_per_prompt=int(len(seeds)),
            )
        tg1 = time.perf_counter()
        local_gen_sec += float(tg1 - tg0)

        rows = []
        for s, img in zip(seeds, out.images):
            img_path = samples_dir / f"{pid}_{int(s)}.png"
            if img_path.exists() and (not _bool(args.overwrite)):
                continue
            img.save(str(img_path))
            rows.append(
                {
                    "prompt_id": pid,
                    "prompt": prompt,
                    "seed": int(s),
                    "image_path": str(img_path),
                    "mode": mode,
                    "base_model_path": str(base_model_path),
                    "peft_adapter_dir": str(peft_adapter_dir),
                    "rl_checkpoint_dir": str(ckpt_dir) if ckpt_dir is not None else "",
                }
            )
            local_images += 1
        _append_manifest(rows)
        local_done += 1

        # free memory aggressively between items
        try:
            del out
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # progress log (rank0): local shard progress (avoid collectives in loop)
        if accelerator.is_main_process:
            tnow = time.perf_counter()
            if (local_done % log_every == 0) or ((tnow - last_log_t) >= log_every_sec):
                elapsed = time.perf_counter() - t0
                eff_done = max(1, local_done - local_skipped)
                per_prompt = (local_gen_sec / eff_done) if eff_done > 0 else 0.0
                per_img = (local_gen_sec / max(1, local_images)) if local_images > 0 else 0.0
                remaining = max(0, shard_total - local_done)
                eta = per_prompt * remaining
                ips = (local_images / local_gen_sec) if local_gen_sec > 1e-6 else 0.0
                print(
                    f"{_now_ts()} | INFO | infer | progress(rank0 shard) prompts={local_done}/{shard_total} "
                    f"saved_images={local_images} skipped={local_skipped} elapsed={_fmt_sec(elapsed)} eta~{_fmt_sec(eta)} "
                    f"gen_sec/prompt={per_prompt:.2f} gen_sec/img={per_img:.2f} imgs/s={ips:.2f}",
                    flush=True,
                )
                last_log_t = tnow

    accelerator.wait_for_everyone()

    # merge manifests on rank0
    if save_manifest and accelerator.is_main_process:
        merged = manifest_dir / "infer.jsonl"
        with merged.open("w", encoding="utf-8") as w:
            for r in range(world):
                p = manifest_dir / f"infer_rank{r}.jsonl"
                if not p.exists():
                    continue
                w.write(p.read_text(encoding="utf-8", errors="replace"))
        print(f"[rank0] Saved merged manifest: {merged}", flush=True)

    # final summary: gather counters at end (safe collective point)
    elapsed_total = time.perf_counter() - t0
    done_g = accelerator.gather(torch.tensor([local_done], device=device, dtype=torch.int64))
    img_g = accelerator.gather(torch.tensor([local_images], device=device, dtype=torch.int64))
    gen_g = accelerator.gather(torch.tensor([local_gen_sec], device=device, dtype=torch.float32))
    skip_g = accelerator.gather(torch.tensor([local_skipped], device=device, dtype=torch.int64))

    if accelerator.is_main_process:
        done = int(done_g.sum().item())
        imgs = int(img_g.sum().item())
        gen_sec = float(gen_g.sum().item())
        skipped = int(skip_g.sum().item())
        ips = (imgs / gen_sec) if gen_sec > 1e-6 else 0.0
        print(
            f"{_now_ts()} | INFO | infer | done prompts={done}/{total_prompts} saved_images={imgs} skipped={skipped} "
            f"gen_total={_fmt_sec(gen_sec)} elapsed={_fmt_sec(elapsed_total)} imgs/s={ips:.2f}",
            flush=True,
        )

    # per-rank line (useful for debugging imbalance)
    print(
        f"{_now_ts()} | INFO | infer | rank{rank} done prompts={local_done}/{shard_total} saved_images={local_images} skipped={local_skipped} gen_total={_fmt_sec(local_gen_sec)}",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

