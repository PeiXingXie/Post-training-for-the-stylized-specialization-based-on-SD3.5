from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Optional, Tuple


def build_cache_key(*, kind: str, endpoint: str, prompt: str, image_path: str) -> str:
    # kind: "slot" | "style" | "artifact" | "clip"
    return json.dumps(
        {"kind": kind, "endpoint": endpoint, "prompt": prompt, "image_path": image_path},
        ensure_ascii=False,
        sort_keys=True,
    )


@dataclass
class CacheEntry:
    value: Optional[float]
    ok: bool
    ts: float
    error: str


class SqliteCacheStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reward_cache (
              k TEXT PRIMARY KEY,
              ok INTEGER NOT NULL,
              v REAL,
              ts REAL NOT NULL,
              err TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> Optional[CacheEntry]:
        with self._lock:
            cur = self._conn.execute("SELECT ok, v, ts, err FROM reward_cache WHERE k=?", (key,))
            row = cur.fetchone()
        if row is None:
            return None
        ok_i, v, ts, err = row
        return CacheEntry(value=(None if v is None else float(v)), ok=bool(ok_i), ts=float(ts), error=str(err))

    def set(self, key: str, *, ok: bool, value: Optional[float], error: str) -> None:
        ts = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO reward_cache (k, ok, v, ts, err) VALUES (?, ?, ?, ?, ?)",
                (key, 1 if ok else 0, None if value is None else float(value), float(ts), str(error or "")),
            )
            self._conn.commit()

    def close(self) -> None:
        try:
            with self._lock:
                self._conn.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

