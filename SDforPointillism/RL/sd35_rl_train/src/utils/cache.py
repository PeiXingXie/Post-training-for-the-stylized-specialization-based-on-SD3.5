from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, Hashable, Optional, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass
class LRUCache(Generic[K, V]):
    max_size: int = 4096

    def __post_init__(self):
        self._d: "OrderedDict[K, V]" = OrderedDict()

    def get(self, key: K) -> Optional[V]:
        if key not in self._d:
            return None
        v = self._d.pop(key)
        self._d[key] = v
        return v

    def set(self, key: K, value: V) -> None:
        if key in self._d:
            self._d.pop(key)
        self._d[key] = value
        if len(self._d) > int(self.max_size):
            self._d.popitem(last=False)

