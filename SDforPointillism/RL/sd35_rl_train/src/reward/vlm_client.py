from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import requests

from ..utils.retry import RetryConfig, with_retry
from .cache_store import SqliteCacheStore, build_cache_key
from .hard_coding import compute_artifact_penalty, compute_slot_reward, compute_style_reward


def _openai_url(endpoint: str) -> str:
    b = (endpoint or "").strip().rstrip("/")
    # historical default in task_card: ".../judge" -> treat as router base url
    if b.endswith("/judge"):
        b = b[: -len("/judge")]
    if b.endswith("/v1/chat/completions"):
        return b
    if "/v1/" in b:
        # allow user to pass already-openai-like url
        return b
    return b + "/v1/chat/completions"


def _load_image_as_data_url(image_path: str) -> str:
    p = Path(image_path)
    raw = p.read_bytes()
    ext = p.suffix.lower().lstrip(".") or "png"
    mime = "image/png"
    if ext in ("jpg", "jpeg"):
        mime = "image/jpeg"
    elif ext == "webp":
        mime = "image/webp"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64," + b64


def _extract_json_object(text: str) -> Dict[str, Any]:
    """
    Parse a JSON object from model text. Tolerant to leading/trailing noise.
    """
    s = (text or "").strip()
    if not s:
        raise ValueError("empty content")
    if s.startswith("{") and s.endswith("}"):
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    # fallback: pick first {...} block
    i = s.find("{")
    j = s.rfind("}")
    if i >= 0 and j > i:
        obj = json.loads(s[i : j + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("cannot parse json object")


def _extract_openai_text(resp_json: Dict[str, Any]) -> str:
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("bad openai response: missing choices")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    # some servers may return list parts
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text") or ""))
        return "\n".join(texts).strip()
    raise ValueError(f"bad openai response content: {type(content)}")


@dataclass
class VLMJudgeClient:
    endpoint: str
    model: str
    max_tokens: int
    timeout_sec: float
    retry: RetryConfig
    cache: Optional[SqliteCacheStore] = None
    enable_cache: bool = True

    def _call_task_json(
        self,
        *,
        task: str,
        task_inputs: Mapping[str, Any],
        image_path: str,
        # IMPORTANT:
        # Do NOT default to a huge value (e.g. 32768). vLLM validates (prompt_tokens + max_tokens) <= max_model_len,
        # and will return HTTP 400 if max_tokens is too large, causing all rewards to become invalid.
        max_tokens: Optional[int] = None,
    ) -> tuple[Optional[Dict[str, Any]], int, str]:
        url = _openai_url(self.endpoint)

        def _call() -> Dict[str, Any]:
            data_url = _load_image_as_data_url(image_path)
            mt_raw = int(self.max_tokens) if max_tokens is None else int(max_tokens)
            mt = int(max(1, min(mt_raw, 4096)))
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                # This project uses an OpenAI-compatible VLM endpoint with two extra fields:
                # - task: "SlotCheck" | "Style_Artifact"
                # - task_inputs: JSON payload for the router/server-side prompt injection
                "task": str(task),
                "task_inputs": dict(task_inputs),
                "max_tokens": mt,
                "temperature": 0,
            }
            r = requests.post(url, json=payload, timeout=float(self.timeout_sec))
            if r.status_code != 200:
                # Include body to help debugging (vLLM often returns validation details here).
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:800]}")
            j = r.json()
            text = _extract_openai_text(j)
            return _extract_json_object(text)

        val, retry_count, err = with_retry(_call, cfg=self.retry)
        if val is None:
            return None, int(retry_count), err or f"{task}_failed"
        return dict(val), int(retry_count), ""

    def score_slot(self, *, raw_caption: str, slot_dict: Mapping[str, Any], image_path: str) -> tuple[Optional[float], int, str]:
        """
        Call VLM SlotCheck task, parse checklist JSON, compute scalar slot reward via hard coding.
        Cached as float in SQLite (kind="slot").
        """
        url = _openai_url(self.endpoint)
        task_inputs = {"raw_caption": str(raw_caption), "slot_dict": dict(slot_dict)}
        prompt_sig = json.dumps(task_inputs, ensure_ascii=False, sort_keys=True)
        key = build_cache_key(kind="slot", endpoint=url, prompt=prompt_sig, image_path=image_path)

        if self.enable_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return hit.value, 0, "" if hit.ok else hit.error

        j, retry_count, err = self._call_task_json(task="SlotCheck", task_inputs=task_inputs, image_path=image_path)
        if j is None:
            if self.enable_cache and self.cache is not None:
                self.cache.set(key, ok=False, value=None, error=err or "slot_failed")
            return None, int(retry_count), err or "slot_failed"
        try:
            score = float(compute_slot_reward(j))
        except Exception as e:
            if self.enable_cache and self.cache is not None:
                self.cache.set(key, ok=False, value=None, error=f"slot_hardcoding_failed:{e}")
            return None, int(retry_count), f"slot_hardcoding_failed:{e}"
        if self.enable_cache and self.cache is not None:
            self.cache.set(key, ok=True, value=float(score), error="")
        return float(score), int(retry_count), ""

    def score_style_artifact(self, *, image_path: str) -> tuple[Optional[float], Optional[float], int, str]:
        """
        Call VLM Style_Artifact task ONCE and compute:
        - style reward (kind="style")
        - artifact penalty (kind="artifact")
        Both cached as floats in SQLite.
        """
        url = _openai_url(self.endpoint)
        key_style = build_cache_key(kind="style", endpoint=url, prompt="{}", image_path=image_path)
        key_art = build_cache_key(kind="artifact", endpoint=url, prompt="{}", image_path=image_path)

        if self.enable_cache and self.cache is not None:
            hs = self.cache.get(key_style)
            ha = self.cache.get(key_art)
            if hs is not None and ha is not None and hs.ok and ha.ok:
                return hs.value, ha.value, 0, ""
            # If any cached failure exists, return failure early (conservative).
            if hs is not None and (not hs.ok):
                return None, None, 0, hs.error
            if ha is not None and (not ha.ok):
                return None, None, 0, ha.error

        j, retry_count, err = self._call_task_json(task="Style_Artifact", task_inputs={}, image_path=image_path)
        if j is None:
            if self.enable_cache and self.cache is not None:
                self.cache.set(key_style, ok=False, value=None, error=err or "style_artifact_failed")
                self.cache.set(key_art, ok=False, value=None, error=err or "style_artifact_failed")
            return None, None, int(retry_count), err or "style_artifact_failed"

        try:
            style = float(compute_style_reward(j))
            art = float(compute_artifact_penalty(j))
        except Exception as e:
            if self.enable_cache and self.cache is not None:
                self.cache.set(key_style, ok=False, value=None, error=f"style_artifact_hardcoding_failed:{e}")
                self.cache.set(key_art, ok=False, value=None, error=f"style_artifact_hardcoding_failed:{e}")
            return None, None, int(retry_count), f"style_artifact_hardcoding_failed:{e}"

        if self.enable_cache and self.cache is not None:
            self.cache.set(key_style, ok=True, value=float(style), error="")
            self.cache.set(key_art, ok=True, value=float(art), error="")
        return float(style), float(art), int(retry_count), ""

