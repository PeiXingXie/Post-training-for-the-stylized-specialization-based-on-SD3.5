from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RetryConfig:
    timeout_sec: float = 30.0
    max_retry: int = 3
    backoff_sec: float = 2.0


def with_retry(
    fn: Callable[[], T],
    *,
    cfg: RetryConfig,
    on_retry: Optional[Callable[[int, Exception], None]] = None,
) -> tuple[Optional[T], int, Optional[str]]:
    """
    返回 (result_or_none, retry_count, final_error_str_or_none)
    - retry_count：实际重试次数（0 表示一次成功）
    """
    last_err: Optional[str] = None
    attempts = int(cfg.max_retry) + 1
    for attempt in range(attempts):
        try:
            return fn(), attempt, None
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt >= attempts - 1:
                break
            if on_retry is not None:
                on_retry(attempt + 1, e)
            time.sleep(float(cfg.backoff_sec))
    return None, int(cfg.max_retry), last_err

