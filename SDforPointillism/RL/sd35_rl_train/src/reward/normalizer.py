from __future__ import annotations

import json
import re
from typing import Any, Optional


def clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


def cosine_to_01(cosine_sim: float) -> float:
    # cosine in [-1, 1] -> [0, 1]
    return clamp01((float(cosine_sim) + 1.0) * 0.5)


_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


def parse_score_any(x: Any) -> Optional[float]:
    """
    解析任意 VLM 输出为 float。
    支持：
    - 直接 float/int
    - JSON 字符串：{"score": 0.7} / {"value": 0.7}
    - 纯数字字符串或包含数字的字符串
    """
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        # try json first
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                for k in ("score", "value", "reward"):
                    if k in obj:
                        v = obj.get(k)
                        if isinstance(v, (int, float)):
                            return float(v)
                        if isinstance(v, str):
                            m = _NUM_RE.search(v)
                            return float(m.group(1)) if m else None
            except Exception:
                pass
        m = _NUM_RE.search(s)
        if not m:
            return None
        return float(m.group(1))
    return None


def normalize_vlm_score(x: Any) -> Optional[float]:
    v = parse_score_any(x)
    if v is None:
        return None
    return clamp01(float(v))

