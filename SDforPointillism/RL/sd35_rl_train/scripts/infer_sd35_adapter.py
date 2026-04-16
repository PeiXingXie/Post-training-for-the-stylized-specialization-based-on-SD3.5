from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional


_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _dtype_from_str(s: str):
    import torch

    if s == "bfloat16":
        return torch.bfloat16
    if s == "float16":
        return torch.float16
    if s == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {s}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SD3.5 inference with optional adapter (RL LoRA state or OFT/PEFT adapter dir).")
    p.add_argument("--base_model_path", type=str, required=True, help="Diffusers SD3.5 model directory.")
    p.add_argument("--adapter_path", type=str, default="", help="Adapter path: RL lora_state.pt file OR OFT/PEFT adapter directory.")
    p.add_argument("--adapter_type", type=str, default="auto", choices=["auto", "rl_lora_state", "peft_dir"])
    p.add_argument("--merge_and_unload", action="store_true", default=False, help="For peft_dir: merge adapter into transformer for inference.")

    # For RL lora_state.pt: LoRA structure must match training
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument(
        "--lora_target_modules",
        type=str,
        default="to_q,to_k,to_v,to_out.0",
        help="Comma-separated module suffixes. Must match training-time injection.",
    )

    p.add_argument("--device", type=str, default=None, help='e.g. "cuda", "cuda:0", "cpu"')
    p.add_argument("--torch_dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--use_safetensors", action="store_true", default=True)
    p.add_argument("--no_use_safetensors", action="store_false", dest="use_safetensors")

    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--negative_prompt", type=str, default=None)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--guidance", type=float, default=4.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--num_images_per_prompt", type=int, default=1)
    p.add_argument("--max_sequence_length", type=int, default=256)
    p.add_argument("--out", type=str, required=True)
    return p


def _split_list(s: str) -> list[str]:
    xs = [x.strip() for x in (s or "").split(",")]
    return [x for x in xs if x]


def _detect_adapter_type(path: str) -> str:
    p = Path(path)
    if p.is_dir():
        return "peft_dir"
    if p.is_file() and p.name.endswith(".pt"):
        return "rl_lora_state"
    return "peft_dir"


def _apply_adapter(pipe, args) -> None:
    """
    支持：
    - peft_dir：PeftModel.from_pretrained(transformer, adapter_dir)
    - rl_lora_state：对 transformer 注入 LoRA，然后加载 lora_state.pt
    """
    adapter_path = str(args.adapter_path or "").strip()
    if not adapter_path:
        return

    at = str(args.adapter_type)
    if at == "auto":
        at = _detect_adapter_type(adapter_path)

    if at == "peft_dir":
        from peft import PeftModel

        peft_transformer = PeftModel.from_pretrained(pipe.transformer, adapter_path)
        if bool(args.merge_and_unload):
            pipe.transformer = peft_transformer.merge_and_unload()
        else:
            pipe.transformer = peft_transformer
        return

    if at == "rl_lora_state":
        import torch

        from src.models.lora import LoRAConfig, inject_lora_to_transformer, set_lora_state_dict

        target_modules = _split_list(args.lora_target_modules)
        peft_transformer = inject_lora_to_transformer(
            pipe.transformer,
            LoRAConfig(
                r=int(args.lora_r),
                alpha=int(args.lora_alpha),
                dropout=float(args.lora_dropout),
                target_modules=target_modules,
            ),
        )
        state = torch.load(str(adapter_path), map_location="cpu")
        set_lora_state_dict(peft_transformer, state)
        pipe.transformer = peft_transformer
        return

    raise ValueError(f"Unknown adapter_type: {at}")


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_argparser().parse_args()

    import torch
    from diffusers import StableDiffusion3Pipeline

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.torch_dtype == "auto":
        if str(device).startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = _dtype_from_str(args.torch_dtype)

    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.base_model_path,
        torch_dtype=dtype,
        use_safetensors=bool(args.use_safetensors),
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    # Upcast VAE to fp32 for decode stability (avoids float32 latents vs bf16 bias mismatch).
    try:
        if hasattr(pipe, "upcast_vae"):
            pipe.upcast_vae()
        else:
            pipe.vae.to(dtype=torch.float32)
    except Exception:
        pass

    _apply_adapter(pipe, args)

    generator: Optional[torch.Generator] = None
    if args.seed is not None:
        generator = torch.Generator(device=device).manual_seed(int(args.seed))

    kwargs = {
        "max_sequence_length": int(args.max_sequence_length),
        "num_images_per_prompt": int(args.num_images_per_prompt),
    }
    if args.height is not None:
        kwargs["height"] = int(args.height)
    if args.width is not None:
        kwargs["width"] = int(args.width)

    with torch.inference_mode():
        out = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=int(args.steps),
            guidance_scale=float(args.guidance),
            generator=generator,
            **kwargs,
        )

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 若 num_images_per_prompt>1，保存第一张；你也可以改成保存多张
    img = out.images[0]
    img.save(str(out_path))
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

