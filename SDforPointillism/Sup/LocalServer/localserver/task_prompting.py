from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Tuple

import yaml

from .utils import project_root


@dataclass(frozen=True)
class TaskSpec:
    module_filename: str
    task_name: str


_TASK_ALIASES: Dict[str, TaskSpec] = {
    # Prompts/Style_Artifact.py
    "style_artifact": TaskSpec("Style_Artifact.py", "Style_Artifact"),
    "style-artifact": TaskSpec("Style_Artifact.py", "Style_Artifact"),
    "artifact": TaskSpec("Style_Artifact.py", "Style_Artifact"),
    "styleartifact": TaskSpec("Style_Artifact.py", "Style_Artifact"),
    # Prompts/SlotCheck.py
    "slotcheck": TaskSpec("SlotCheck.py", "SlotCheck"),
    "slot_check": TaskSpec("SlotCheck.py", "SlotCheck"),
    "slot-check": TaskSpec("SlotCheck.py", "SlotCheck"),
    "slot": TaskSpec("SlotCheck.py", "SlotCheck"),
}

_PROMPT_CACHE: Dict[Path, Tuple[str, str]] = {}


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def _norm_task_name(s: Any) -> str:
    return str(s or "").strip().lower()


def _to_block(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float, bool)):
        return str(v)
    try:
        return yaml.safe_dump(v, allow_unicode=True, sort_keys=False).strip()
    except Exception:
        return str(v)


def _load_prompts_from_file(prompt_file: Path) -> Tuple[str, str]:
    cached = _PROMPT_CACHE.get(prompt_file)
    if cached is not None:
        return cached

    if not prompt_file.exists():
        raise FileNotFoundError(f"prompt file not found: {prompt_file}")

    mod_name = f"_localserver_prompt_{prompt_file.stem}_{abs(hash(str(prompt_file)))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(prompt_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load prompt module: {prompt_file}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]

    system_prompt = getattr(mod, "system_prompt", None)
    user_prompt = getattr(mod, "user_prompt", None)
    if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
        raise ValueError(f"prompt module must define str system_prompt and user_prompt: {prompt_file}")

    out = (system_prompt, user_prompt)
    _PROMPT_CACHE[prompt_file] = out
    return out


def _extract_media_parts(payload: Mapping[str, Any]) -> list[dict]:
    out: list[dict] = []
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return out
    for m in messages:
        if not isinstance(m, Mapping):
            continue
        if str(m.get("role") or "").lower() != "user":
            continue
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and str(part.get("type") or "").lower() != "text":
                    out.append(dict(part))
    return out


def _build_task_messages(task_system: str, task_user: str, *, media_parts: list[dict]) -> list[dict]:
    system_msg: dict = {"role": "system", "content": task_system}
    if media_parts:
        user_msg: dict = {"role": "user", "content": [{"type": "text", "text": task_user}, *media_parts]}
    else:
        user_msg = {"role": "user", "content": task_user}
    return [system_msg, user_msg]


def apply_task_prompts(payload: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    task_raw = payload.get("task")
    if task_raw is None:
        task_raw = payload.get("task_type")
    task_key = _norm_task_name(task_raw)
    spec = _TASK_ALIASES.get(task_key) or _TASK_ALIASES.get(task_key.replace(" ", ""))
    if spec is None:
        return payload

    root = project_root()
    prompt_file = root / "Prompts" / spec.module_filename
    system_prompt, user_prompt_tpl = _load_prompts_from_file(prompt_file)

    inputs = payload.get("task_inputs")
    if inputs is None:
        inputs = payload.get("inputs")
    if not isinstance(inputs, Mapping):
        inputs = {}

    if spec.task_name.lower() == "slotcheck":
        slot_dict = inputs.get("slot_dict")
        if isinstance(slot_dict, Mapping):
            merged = dict(inputs)
            for k in ("objects", "attributes", "counts", "relations", "scene_background"):
                if k not in merged:
                    merged[k] = slot_dict.get(k)
            inputs = merged

    fmt: Dict[str, Any] = {}
    for k, v in dict(inputs).items():
        fmt[str(k)] = _to_block(v)
    task_user = user_prompt_tpl.format_map(_SafeFormatDict(fmt))

    media_parts = _extract_media_parts(payload)
    new_payload = dict(payload)
    new_payload["messages"] = _build_task_messages(system_prompt, task_user, media_parts=media_parts)

    for k in ("task", "task_type", "task_inputs", "inputs"):
        new_payload.pop(k, None)

    return new_payload

