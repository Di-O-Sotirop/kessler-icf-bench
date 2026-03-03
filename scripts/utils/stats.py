#!/usr/bin/env python3
from __future__ import annotations

import statistics
from typing import List, Tuple


def reduce_samples(samples: List[float], reducer: str) -> float:
    if not samples:
        raise ValueError("reduce_samples: empty samples")
    if reducer == "median":
        return statistics.median(samples)
    if reducer == "mean":
        return statistics.mean(samples)
    raise ValueError(f"Unknown reducer: {reducer}")


def std_samples(samples: List[float]) -> float:
    # Use sample stdev when >=2, else 0.0
    if len(samples) < 2:
        return 0.0
    return statistics.stdev(samples)