from __future__ import annotations

"""
SD3.5 inference daemon (JSON Lines over TCP), with optional adapter.

Protocol (one request per line, one response per line):

Request:
  {"cmd":"ping"}
  {"cmd":"generate",
    "prompt":"...", "out":"/abs/out.png",
    "negative_prompt":"...", "steps":40, "guidance":4.5,
    "seed":123, "height":1024, "width":1024,
    "max_sequence_length":256, "num_images_per_prompt":1
  }

If you want to change adapter without restarting:
  {"cmd":"set_adapter",
    "adapter_path":"...", "adapter_type":"auto|rl_lora_state|peft_dir",
    "merge_and_unload": false,
    "lora_r":8, "lora_alpha":16, "lora_dropout":0.0,
    "lora_target_modules":"to_q,to_k,to_v,to_out.0"
  }

Response:
  {"ok": true, "result": {...}}
  {"ok": false, "error": "message"}
"""

import argparse
import json
import socketserver
import threading
import time
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


_LOCK = threading.Lock()
_REQ_ID = 0

# Ensure project root (sd35_rl_train/) is on sys.path so `import src.*` works
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _json_dumps(obj: Dict[str, Any]) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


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


class ModelState:
    def __init__(self, *, pipe, device: str):
        self.pipe = pipe
        self.device = device
        self.adapter_path = ""
        self.adapter_type = ""
        self.logger = None

    def set_adapter(self, req: Dict[str, Any]) -> None:
        adapter_path = str(req.get("adapter_path") or "").strip()
        if not adapter_path:
            # reset: keep base transformer
            return

        at = str(req.get("adapter_type") or "auto")
        if at == "auto":
            at = _detect_adapter_type(adapter_path)

        if at == "peft_dir":
            from peft import PeftModel

            peft_transformer = PeftModel.from_pretrained(self.pipe.transformer, adapter_path)
            if bool(req.get("merge_and_unload", False)):
                self.pipe.transformer = peft_transformer.merge_and_unload()
            else:
                self.pipe.transformer = peft_transformer
        elif at == "rl_lora_state":
            import torch
            from src.models.lora import LoRAConfig, inject_lora_to_transformer, set_lora_state_dict

            target_modules = _split_list(str(req.get("lora_target_modules") or "to_q,to_k,to_v,to_out.0"))
            peft_transformer = inject_lora_to_transformer(
                self.pipe.transformer,
                LoRAConfig(
                    r=int(req.get("lora_r", 8)),
                    alpha=int(req.get("lora_alpha", 16)),
                    dropout=float(req.get("lora_dropout", 0.0)),
                    target_modules=target_modules,
                ),
            )
            state = torch.load(adapter_path, map_location="cpu")
            set_lora_state_dict(peft_transformer, state)
            self.pipe.transformer = peft_transformer
        else:
            raise ValueError(f"Unknown adapter_type: {at}")

        self.adapter_path = adapter_path
        self.adapter_type = at
        if self.logger is not None:
            self.logger.info(f"adapter_set type={self.adapter_type} path={self.adapter_path}")


class Handler(socketserver.StreamRequestHandler):
    model_state: Optional[ModelState] = None

    def handle(self) -> None:
        raw = self.rfile.readline()
        if not raw:
            return
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            self.wfile.write(_json_dumps({"ok": False, "error": "Invalid JSON"}))
            return

        cmd = req.get("cmd")
        if cmd == "ping":
            ms = self.model_state
            self.wfile.write(
                _json_dumps(
                    {
                        "ok": True,
                        "result": {
                            "msg": "pong",
                            "device": getattr(ms, "device", ""),
                            "adapter_path": getattr(ms, "adapter_path", ""),
                            "adapter_type": getattr(ms, "adapter_type", ""),
                        },
                    }
                )
            )
            return

        if cmd == "set_adapter":
            try:
                with _LOCK:
                    assert self.model_state is not None
                    self.model_state.set_adapter(req)
                self.wfile.write(_json_dumps({"ok": True, "result": {"msg": "adapter_set"}}))
            except Exception as e:
                self.wfile.write(_json_dumps({"ok": False, "error": str(e)}))
            return

        if cmd != "generate":
            self.wfile.write(_json_dumps({"ok": False, "error": f"Unknown cmd: {cmd}"}))
            return

        prompt = req.get("prompt")
        out = req.get("out")
        if not isinstance(prompt, str) or not prompt.strip():
            self.wfile.write(_json_dumps({"ok": False, "error": "Missing/empty prompt"}))
            return
        if not isinstance(out, str) or not out.strip():
            self.wfile.write(_json_dumps({"ok": False, "error": "Missing/empty out"}))
            return

        negative_prompt = req.get("negative_prompt", None)
        steps = int(req.get("steps", 40))
        guidance = float(req.get("guidance", 4.5))
        seed = req.get("seed", None)
        if seed is not None:
            seed = int(seed)

        extra_kwargs: Dict[str, Any] = {}
        for k in ("height", "width", "num_images_per_prompt", "max_sequence_length"):
            if k in req and req[k] is not None:
                extra_kwargs[k] = int(req[k])

        try:
            import torch

            out_path = Path(out).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)

            generator = None
            if seed is not None:
                generator = torch.Generator(device=self.model_state.device).manual_seed(seed)

            # request id + logging
            global _REQ_ID
            with _LOCK:
                _REQ_ID += 1
                req_id = int(_REQ_ID)

            ms = self.model_state
            logger = getattr(ms, "logger", None)
            t0 = time.perf_counter()
            if logger is not None:
                logger.info(
                    f"[req={req_id}] start out={out_path} steps={steps} guidance={guidance} seed={seed} "
                    f"size={extra_kwargs.get('height','?')}x{extra_kwargs.get('width','?')} "
                    f"adapter={ms.adapter_type}:{ms.adapter_path}"
                )

            # progress callback
            progress_every = int(req.get("progress_every", 5))
            progress_every = max(1, progress_every)

            def _log_progress(step_i: Optional[int], timestep_any: Any) -> None:
                if logger is None:
                    return
                if step_i is None:
                    return
                if (step_i % progress_every) != 0 and (step_i != (steps - 1)):
                    return
                ts_val = None
                try:
                    if torch.is_tensor(timestep_any):
                        ts_val = float(timestep_any.detach().cpu().item())
                    elif isinstance(timestep_any, (int, float)):
                        ts_val = float(timestep_any)
                except Exception:
                    ts_val = None
                if ts_val is None:
                    logger.info(f"[req={req_id}] progress {step_i+1}/{steps}")
                else:
                    logger.info(f"[req={req_id}] progress {step_i+1}/{steps} timestep={ts_val:.6g}")

            def _supports_kw(fn, name: str) -> bool:
                import inspect

                try:
                    sig = inspect.signature(fn)
                    return name in sig.parameters
                except Exception:
                    return False

            call = ms.pipe.__call__
            call_kwargs: Dict[str, Any] = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "generator": generator,
                **extra_kwargs,
            }

            if _supports_kw(call, "callback_on_step_end"):
                def _cb_on_step_end(*args, **kwargs):
                    # common signature: (pipe, step_index, timestep, callback_kwargs)
                    step_i = None
                    ts = None
                    cb_kwargs = None
                    for a in args:
                        if isinstance(a, int):
                            step_i = a
                        elif torch.is_tensor(a) and a.ndim == 0:
                            ts = a
                        elif isinstance(a, dict):
                            cb_kwargs = a
                    step_i = kwargs.get("step", kwargs.get("step_index", step_i))
                    ts = kwargs.get("timestep", ts)
                    _log_progress(int(step_i) if step_i is not None else None, ts)
                    # must return callback_kwargs for diffusers new callback API
                    if cb_kwargs is not None:
                        return cb_kwargs
                    if "callback_kwargs" in kwargs and isinstance(kwargs["callback_kwargs"], dict):
                        return kwargs["callback_kwargs"]
                    return {}

                call_kwargs["callback_on_step_end"] = _cb_on_step_end
                if _supports_kw(call, "callback_on_step_end_tensor_inputs"):
                    # we only log step/timestep, no need to pass tensors back
                    call_kwargs["callback_on_step_end_tensor_inputs"] = []
            elif _supports_kw(call, "callback"):
                def _cb(step_i: int, timestep: int, latents):
                    _log_progress(int(step_i), timestep)

                call_kwargs["callback"] = _cb
                call_kwargs["callback_steps"] = 1

            with _LOCK, torch.inference_mode():
                assert self.model_state is not None
                out_obj = ms.pipe(**call_kwargs)
            img = out_obj.images[0]
            img.save(str(out_path))

            dt = time.perf_counter() - t0
            if logger is not None:
                logger.info(f"[req={req_id}] done out={out_path} elapsed_sec={dt:.3f}")

            self.wfile.write(
                _json_dumps(
                    {
                        "ok": True,
                        "result": {
                            "out": str(out_path),
                            "steps": steps,
                            "guidance": guidance,
                            "seed": seed,
                        },
                    }
                )
            )
        except Exception as e:
            self.wfile.write(_json_dumps({"ok": False, "error": str(e)}))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=6320)
    p.add_argument("--base_model_path", type=str, required=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--torch_dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--use_safetensors", action="store_true", default=True)
    p.add_argument("--no_use_safetensors", action="store_false", dest="use_safetensors")
    p.add_argument("--log_dir", type=str, default="./daemon_logs", help="Directory for daemon logs.")
    p.add_argument("--progress_every", type=int, default=5, help="Log progress every N steps.")

    # optional adapter at startup
    p.add_argument("--adapter_path", type=str, default="")
    p.add_argument("--adapter_type", type=str, default="auto", choices=["auto", "rl_lora_state", "peft_dir"])
    p.add_argument("--merge_and_unload", action="store_true", default=False)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--lora_target_modules", type=str, default="to_q,to_k,to_v,to_out.0")
    return p


def _dtype_from_str(s: str):
    import torch

    if s == "bfloat16":
        return torch.bfloat16
    if s == "float16":
        return torch.float16
    if s == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {s}")


def main() -> None:
    args = build_argparser().parse_args()

    import torch
    from diffusers import StableDiffusion3Pipeline
    from src.utils.logger import setup_logging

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

    ms = ModelState(pipe=pipe, device=str(device))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 以时间戳作为日志文件名前缀，避免多次启动覆盖/混淆
    ms.logger = setup_logging(log_dir=Path(args.log_dir), name=f"sd35_daemon_{ts}", rank=0)
    if str(args.adapter_path or "").strip():
        ms.set_adapter(
            {
                "adapter_path": args.adapter_path,
                "adapter_type": args.adapter_type,
                "merge_and_unload": bool(args.merge_and_unload),
                "lora_r": int(args.lora_r),
                "lora_alpha": int(args.lora_alpha),
                "lora_dropout": float(args.lora_dropout),
                "lora_target_modules": str(args.lora_target_modules),
            }
        )

    Handler.model_state = ms

    with socketserver.TCPServer((args.host, args.port), Handler) as srv:
        srv.allow_reuse_address = True
        ms.logger.info(
            f"SD3.5 adapter daemon listening on {args.host}:{args.port} "
            f"(device={device}, adapter={ms.adapter_type}:{ms.adapter_path}, progress_every={args.progress_every})"
        )
        srv.serve_forever()


if __name__ == "__main__":
    main()

