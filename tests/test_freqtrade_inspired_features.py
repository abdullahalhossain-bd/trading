import pytest

from trading_intelligence.freqtrade_inspired_features import (
    FeatureInputError,
    build_causal_ohlcv_features,
)


def _candles(count=40):
    rows = []
    for index in range(count):
        close = 100.0 + index * 0.25
        rows.append({
            "timestamp": f"2026-01-01T00:{index:02d}:00Z",
            "open": close - 0.1,
            "high": close + 0.3,
            "low": close - 0.3,
            "close": close,
            "tick_volume": 100 + index,
            "is_closed": True,
        })
    return rows


def test_builds_causal_features_and_marks_warmup_rows():
    result = build_causal_ohlcv_features(_candles(), timeframe_seconds=60)
    assert result["status"] == "ready"
    assert result["causality"]["uses_future_candles"] is False
    assert result["causality"]["future_targets_included"] is False
    assert result["rows"][0]["features"]["return_1"] is None
    assert result["rows"][-1]["features"]["rsi_14"] is not None
    assert result["rows"][-1]["features"]["atr_pct_14"] is not None
    assert result["rows"][-1]["ready"] is True


def test_future_candle_changes_do_not_change_prior_features():
    original, changed = _candles(), _candles()
    changed[-1] = {**changed[-1], "close": 900.0, "high": 901.0}
    left = build_causal_ohlcv_features(original, timeframe_seconds=60)
    right = build_causal_ohlcv_features(changed, timeframe_seconds=60)
    assert left["rows"][-2]["features"] == right["rows"][-2]["features"]


def test_as_of_excludes_unclosed_bar_and_explicit_partial_bar():
    candles = _candles(3)
    candles[-1]["is_closed"] = False
    result = build_causal_ohlcv_features(
        candles, timeframe_seconds=60, as_of_timestamp="2026-01-01T00:02:30Z"
    )
    assert result["candle_count"] == 2
    assert result["excluded_unclosed_count"] == 1


def test_rejects_naive_timestamp_and_unsorted_candles():
    candles = _candles(3)
    candles[0]["timestamp"] = "2026-01-01T00:00:00"
    with pytest.raises(FeatureInputError, match="timezone"):
        build_causal_ohlcv_features(candles, timeframe_seconds=60)
    candles = _candles(3)
    candles[1], candles[2] = candles[2], candles[1]
    with pytest.raises(FeatureInputError, match="strictly increasing"):
        build_causal_ohlcv_features(candles, timeframe_seconds=60)


def test_missing_volume_is_flagged_not_fabricated():
    candles = _candles(4)
    del candles[2]["tick_volume"]
    result = build_causal_ohlcv_features(candles, timeframe_seconds=60)
    assert result["rows"][2]["features"]["volume_missing"] is True


def test_rejects_invalid_period_configuration():
    with pytest.raises(FeatureInputError, match="periods"):
        build_causal_ohlcv_features(_candles(), timeframe_seconds=60, periods=(14, 14))
