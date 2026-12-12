"""Small dependency-free helpers for processing latency metrics."""

from __future__ import annotations

from collections.abc import Iterable
from math import ceil
from statistics import fmean
from typing import Any


def percentile(values: Iterable[float], percentile_value: float) -> float | None:
    """Return the nearest-rank percentile, or None when there are no samples."""
    samples = sorted(float(value) for value in values)
    if not samples:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile_value must be between 0 and 100.")
    rank = max(1, ceil(percentile_value / 100 * len(samples)))
    return round(samples[rank - 1], 3)


def summarize_durations(values: Iterable[float]) -> dict[str, Any]:
    """Summarize millisecond samples without retaining individual observations."""
    samples = [float(value) for value in values]
    if not samples:
        return {
            "sample_count": 0,
            "total_ms": 0.0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }
    return {
        "sample_count": len(samples),
        "total_ms": round(sum(samples), 3),
        "mean_ms": round(fmean(samples), 3),
        "p50_ms": percentile(samples, 50),
        "p95_ms": percentile(samples, 95),
        "max_ms": round(max(samples), 3),
    }
