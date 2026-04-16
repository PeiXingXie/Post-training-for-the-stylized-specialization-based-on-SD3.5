from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

from .schema import TrainHistoryRow
from ..utils.io import JsonlWriter


class HistoryRecorder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._w = JsonlWriter(self.path)
        self._t0 = time.perf_counter()

    def record(self, row: TrainHistoryRow) -> None:
        d = asdict(row)
        self._w.write(d)

    def close(self) -> None:
        self._w.close()

    @property
    def elapsed(self) -> float:
        return float(time.perf_counter() - self._t0)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def default_history_path(output_dir: Path) -> Path:
    return Path(output_dir) / "history" / "train_history.jsonl"

