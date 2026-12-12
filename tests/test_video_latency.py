from __future__ import annotations

import pytest

from trading_intelligence.video.latency import percentile, summarize_durations


def test_percentile_uses_nearest_rank() -> None:
    assert percentile([40, 10, 30, 20], 50) == 20
    assert percentile([40, 10, 30, 20], 95) == 40


def test_percentile_handles_empty_samples() -> None:
    assert percentile([], 95) is None


@pytest.mark.parametrize("value", [-1, 101])
def test_percentile_rejects_out_of_range_values(value: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1, 2], value)


def test_summarize_durations_returns_latency_statistics() -> None:
    assert summarize_durations([10, 20, 30, 40]) == {
        "sample_count": 4,
        "total_ms": 100.0,
        "mean_ms": 25.0,
        "p50_ms": 20.0,
        "p95_ms": 40.0,
        "max_ms": 40.0,
    }


def test_summarize_durations_handles_no_samples() -> None:
    assert summarize_durations([]) == {
        "sample_count": 0,
        "total_ms": 0.0,
        "mean_ms": None,
        "p50_ms": None,
        "p95_ms": None,
        "max_ms": None,
    }
