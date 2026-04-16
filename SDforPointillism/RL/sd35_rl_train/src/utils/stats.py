from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class SummaryStats:
    mean: float
    var: float
    p50: float
    p90: float
    p99: float


def summarize(values: Iterable[float]) -> Optional[SummaryStats]:
    xs = [float(v) for v in values]
    if not xs:
        return None
    a = np.asarray(xs, dtype=np.float64)
    return SummaryStats(
        mean=float(a.mean()),
        var=float(a.var()),
        p50=float(np.quantile(a, 0.50)),
        p90=float(np.quantile(a, 0.90)),
        p99=float(np.quantile(a, 0.99)),
    )

