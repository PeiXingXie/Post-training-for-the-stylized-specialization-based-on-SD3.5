from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

try:
    import torch
except Exception as e:  # pragma: no cover
    raise RuntimeError("PyTorch is required for clip_eval.") from e

try:
    import open_clip
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "open_clip_torch is required. Please install it: pip install open_clip_torch"
    ) from e


ScoreMode = Literal["all_pairs", "pairwise"]


@dataclass(frozen=True)
class PairItem:
    image_path: str
    text: str


def _infer_amp_dtype(precision: str) -> Optional[torch.dtype]:
    precision = (precision or "").lower().strip()
    if precision in {"fp16", "float16", "half"}:
        return torch.float16
    if precision in {"bf16", "bfloat16"}:
        return torch.bfloat16
    return None


def _resolve_pretrained(pretrained: str) -> str:
    """
    Allow passing either:
    - an OpenCLIP pretrained tag (e.g. "laion2b_s34b_b79k")
    - a local checkpoint FILE path
    - a local DIRECTORY path (will auto-pick common filenames)
    """
    p = (pretrained or "").strip()
    if not p:
        return p

    if not os.path.exists(p):
        return p

    if os.path.isfile(p):
        return p

    if os.path.isdir(p):
        candidates = [
            "open_clip_pytorch_model.bin",
            "pytorch_model.bin",
            "model.safetensors",
            "open_clip_model.safetensors",
            "checkpoint.pt",
            "model.pt",
        ]
        for name in candidates:
            fp = os.path.join(p, name)
            if os.path.isfile(fp):
                return fp

        raise FileNotFoundError(
            "传入的是目录，但未找到可识别的权重文件。请把 --pretrained 指向具体文件，"
            "或把权重文件命名为常见名字之一："
            + ", ".join(candidates)
        )

    return p


class ClipScorer:
    """
    CLIP image-text similarity scorer (GPU-resident).

    Thread-safety:
      - A single ClipScorer instance is safe to call from multiple threads.
      - Internally a lock guards model forward passes. If you want true parallel
        execution across GPUs, run multiple processes (one per GPU).
    """

    def __init__(
        self,
        device: str = "cuda:0",
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        precision: str = "fp16",
    ) -> None:
        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA not available but device={device!r} was requested.")

        self.model_name = model_name
        self.pretrained = pretrained
        self.precision = precision

        self._amp_dtype = _infer_amp_dtype(precision) if self.device.type == "cuda" else None

        # OpenCLIP: model + preprocessing transform + tokenizer
        resolved_pretrained = _resolve_pretrained(pretrained)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=resolved_pretrained,
        )
        model.eval()
        model.to(self.device)

        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self._lock = threading.RLock()

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def _autocast_ctx(self):
        if self.device.type != "cuda" or self._amp_dtype is None:
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type="cuda", dtype=self._amp_dtype)

    def _load_images(self, image_paths: Sequence[str]) -> torch.Tensor:
        images = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            images.append(self.preprocess(img))
        return torch.stack(images, dim=0)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 0), device=self.device)

        feats: list[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            tokens = self.tokenizer(chunk).to(self.device)
            with self._autocast_ctx():
                with self._lock:
                    f = self.model.encode_text(tokens)
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            feats.append(f)
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def encode_images(self, image_paths: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        if not image_paths:
            return torch.empty((0, 0), device=self.device)

        feats: list[torch.Tensor] = []
        for i in range(0, len(image_paths), batch_size):
            chunk_paths = image_paths[i : i + batch_size]
            imgs = self._load_images(chunk_paths).to(self.device)
            with self._autocast_ctx():
                with self._lock:
                    f = self.model.encode_image(imgs)
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            feats.append(f)
        return torch.cat(feats, dim=0)

    def _logit_scale_exp(self) -> float:
        with self._lock:
            v = self.model.logit_scale
        if isinstance(v, torch.Tensor):
            return float(v.detach().exp().float().cpu().item())
        return float(np.exp(float(v)))

    @torch.no_grad()
    def score_image_texts(
        self,
        image_paths: Sequence[str],
        texts: Sequence[str],
        mode: ScoreMode = "all_pairs",
        image_batch_size: int = 64,
        text_batch_size: int = 256,
    ) -> dict:
        """
        Compute similarity between images and texts.

        - mode="all_pairs": returns [n_images, n_texts]
        - mode="pairwise": requires len(image_paths)==len(texts), returns [n]
        """
        if mode not in ("all_pairs", "pairwise"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        if mode == "pairwise" and len(image_paths) != len(texts):
            raise ValueError("pairwise mode requires len(image_paths) == len(texts).")

        img_f = self.encode_images(image_paths, batch_size=image_batch_size)
        txt_f = self.encode_texts(texts, batch_size=text_batch_size)

        logit_scale = self._logit_scale_exp()

        if mode == "all_pairs":
            cosine = (img_f @ txt_f.T).float().cpu().numpy()
            clip_logit = (cosine * logit_scale).astype(np.float32)
            return {
                "mode": mode,
                "cosine_sim": cosine.astype(np.float32),
                "clip_logit": clip_logit,
                "logit_scale_exp": float(logit_scale),
            }

        # pairwise
        cosine_vec = torch.sum(img_f * txt_f, dim=-1).float().cpu().numpy()
        clip_logit_vec = (cosine_vec * logit_scale).astype(np.float32)
        return {
            "mode": mode,
            "cosine_sim": cosine_vec.astype(np.float32),
            "clip_logit": clip_logit_vec,
            "logit_scale_exp": float(logit_scale),
        }

    @torch.no_grad()
    def score_pairs(
        self,
        pairs: Union[Sequence[PairItem], Sequence[Tuple[str, str]]],
        batch_size: int = 64,
    ) -> dict:
        """
        Score list of (image_path, text) pairs. This form is ideal for request-level batching.
        Returns vectors with shape [n_pairs].
        """
        if not pairs:
            return {"cosine_sim": np.zeros((0,), dtype=np.float32), "clip_logit": np.zeros((0,), dtype=np.float32)}

        image_paths: list[str] = []
        texts: list[str] = []
        for item in pairs:
            if isinstance(item, PairItem):
                image_paths.append(item.image_path)
                texts.append(item.text)
            else:
                p, t = item
                image_paths.append(p)
                texts.append(t)

        logit_scale = self._logit_scale_exp()

        cosine_out: list[np.ndarray] = []
        clip_out: list[np.ndarray] = []

        for i in range(0, len(image_paths), batch_size):
            img_chunk = image_paths[i : i + batch_size]
            txt_chunk = texts[i : i + batch_size]

            imgs = self._load_images(img_chunk).to(self.device)
            tokens = self.tokenizer(txt_chunk).to(self.device)

            with self._autocast_ctx():
                with self._lock:
                    img_f = self.model.encode_image(imgs)
                    txt_f = self.model.encode_text(tokens)

            img_f = img_f / img_f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True).clamp_min(1e-12)

            cosine = torch.sum(img_f * txt_f, dim=-1).float().cpu().numpy().astype(np.float32)
            cosine_out.append(cosine)
            clip_out.append((cosine * logit_scale).astype(np.float32))

        return {
            "cosine_sim": np.concatenate(cosine_out, axis=0),
            "clip_logit": np.concatenate(clip_out, axis=0),
            "logit_scale_exp": float(logit_scale),
        }

