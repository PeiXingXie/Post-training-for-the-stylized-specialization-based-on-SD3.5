from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, TypeVar

T = TypeVar("T")


def iter_micro_batches(items: Sequence[T], micro_batch_size: int) -> Iterable[List[T]]:
    m = max(1, int(micro_batch_size))
    for i in range(0, len(items), m):
        yield list(items[i : i + m])

