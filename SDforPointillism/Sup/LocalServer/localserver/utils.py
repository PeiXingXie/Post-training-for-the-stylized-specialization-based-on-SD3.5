from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def abs_path(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return (project_root() / path).resolve()


def ensure_dir(p: str | Path) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_text(p: str | Path) -> str:
    return Path(p).read_text(encoding="utf-8", errors="replace")


def write_text(p: str | Path, s: str) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(s, encoding="utf-8")


def write_json(p: str | Path, obj: Any) -> None:
    write_text(p, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def deep_update(base: MutableMapping[str, Any], override: Mapping[str, Any]) -> MutableMapping[str, Any]:
    for k, v in override.items():
        if (
            k in base
            and isinstance(base.get(k), dict)
            and isinstance(v, Mapping)
        ):
            deep_update(base[k], v)  # type: ignore[index]
        else:
            base[k] = v
    return base


def load_yaml_or_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    raw = read_text(p).strip()
    if not raw:
        return {}
    if p.suffix.lower() in [".json"]:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    obj = yaml.safe_load(raw)
    return obj if isinstance(obj, dict) else {}


def get_nested(d: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return default
        cur = cur[k]
    return cur


def set_if_not_none(dst: Dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        dst[key] = value


def maybe_int(s: Optional[str]) -> Optional[int]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    return int(s)


def parse_csv_ints(s: str) -> list[int]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return [int(p) for p in parts]

