from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class PromptItem:
    prompt_id: str
    prompt: str
    style_tag: str
    metadata: Dict[str, Any]


def _norm_style_tag(x: Optional[str]) -> str:
    s = (x or "").strip()
    return s


def _validate_prompt_text(s: Any) -> str:
    if not isinstance(s, str):
        raise ValueError(f"prompt must be str, got: {type(s)}")
    t = s.strip()
    if not t:
        raise ValueError("prompt is empty")
    return t


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as e:
            raise ValueError(f"Invalid JSONL at line {i+1}: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"JSONL line {i+1} must be object/dict, got: {type(obj)}")
        rows.append(obj)
    return rows


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def load_prompts(path: str) -> List[PromptItem]:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"train_prompts_path not found: {p}")

    if p.suffix.lower() == ".jsonl":
        rows = _read_jsonl(p)
    elif p.suffix.lower() in (".csv", ".tsv"):
        rows = _read_csv(p)
    else:
        raise ValueError(f"Unsupported prompt file suffix: {p.suffix} (expect .jsonl/.csv/.tsv)")

    items: List[PromptItem] = []
    for idx, r in enumerate(rows):
        prompt_id = str(r.get("prompt_id") or r.get("id") or f"p{idx:06d}")

        # common field names
        prompt_raw = r.get("prompt")
        if prompt_raw is None:
            prompt_raw = r.get("raw_caption")
        if prompt_raw is None:
            prompt_raw = r.get("caption")
        prompt = _validate_prompt_text(prompt_raw)

        style_tag = _norm_style_tag(r.get("style_tag") or r.get("style") or "")

        meta = dict(r)
        # normalize: keep original fields but avoid duplicating normalized ones
        meta.setdefault("source_path", str(p))
        items.append(PromptItem(prompt_id=prompt_id, prompt=prompt, style_tag=style_tag, metadata=meta))

    return items


class PromptDataset:
    def __init__(self, items: Sequence[PromptItem]):
        self.items = list(items)

    @classmethod
    def from_path(cls, path: str) -> "PromptDataset":
        return cls(load_prompts(path))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> PromptItem:
        return self.items[int(idx)]


def _parse_json_list(x: Any) -> list[str]:
    """
    CSV 中 slots.* 列通常是 JSON list 字符串，例如 '["a","b"]'。
    解析失败时返回空列表。
    """
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v) for v in x]
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return []
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return [str(v) for v in obj]
        except Exception:
            return []
    return []


def extract_slot_dict(meta: Dict[str, Any]) -> Dict[str, list[str]]:
    """
    从 PromptItem.metadata 中提取 SlotCheck 所需 slot_dict。
    兼容 CSV 列名：
    - slots.objects / slots.attributes / slots.counts / slots.relations / slots.scene_background
    """
    return {
        "objects": _parse_json_list(meta.get("slots.objects")),
        "attributes": _parse_json_list(meta.get("slots.attributes")),
        "counts": _parse_json_list(meta.get("slots.counts")),
        "relations": _parse_json_list(meta.get("slots.relations")),
        "scene_background": _parse_json_list(meta.get("slots.scene_background")),
    }

