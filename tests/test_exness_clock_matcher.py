from datetime import UTC, datetime

from trading_intelligence.video.exness_clock_matcher import (
    find_matching_exness_timestamp,
    resolve_exness_symbol,
)


class FakeProvider:
    def __init__(self, candles):
        self.candles = candles
        self.calls = []

    def fetch_candles(self, **kwargs):
        self.calls.append(kwargs)
        return self.candles


def _candles():
    # Five distinct candle shapes create one exact candidate window.
    return [
        {"open": 10, "high": 13, "low": 9, "close": 12, "timestamp": "2026-01-01T00:00:00+00:00"},
        {"open": 12, "high": 14, "low": 10, "close": 11, "timestamp": "2026-01-01T00:01:00+00:00"},
        {"open": 11, "high": 15, "low": 10, "close": 14, "timestamp": "2026-01-01T00:02:00+00:00"},
        {"open": 14, "high": 15, "low": 11, "close": 12, "timestamp": "2026-01-01T00:03:00+00:00"},
        {"open": 12, "high": 16, "low": 11, "close": 15, "timestamp": "2026-01-01T00:04:00+00:00"},
    ]


def test_resolves_configured_exness_symbol():
    assert resolve_exness_symbol(" btcusd ") == "BTCUSDm"
    assert resolve_exness_symbol("XAUUSDm") == "XAUUSDm"


def test_matches_unique_candle_window_and_returns_only_matched_slice():
    candles = _candles()
    provider = FakeProvider(candles)
    result = find_matching_exness_timestamp(
        "BTCUSD",
        "M1",
        datetime(2026, 1, 2, tzinfo=UTC),
        candles,
        provider=provider,
    )

    assert result.matched is True
    assert result.confidence == 1.0
    assert result.market_time_utc == candles[-1]["timestamp"]
    assert result.matched_candles == candles
    assert result.uniqueness_margin == 1.0
    assert provider.calls[0]["symbol"] == "BTCUSDm"
    assert provider.calls[0]["timeframe"] == "M1"


def test_rejects_ambiguous_duplicate_windows():
    candles = _candles()
    provider = FakeProvider(candles + candles)
    result = find_matching_exness_timestamp(
        "BTCUSD",
        "M1",
        datetime(2026, 1, 2, tzinfo=UTC),
        candles,
        provider=provider,
    )

    assert result.matched is False
    assert result.reason == "ambiguous_chart_match"
    assert result.confidence == 1.0
    assert result.uniqueness_margin == 0.0
    assert result.matched_candles == []


def test_rejects_insufficient_video_shapes_without_fetching():
    provider = FakeProvider([])
    result = find_matching_exness_timestamp(
        "XAUUSD",
        "M5",
        datetime(2026, 1, 2, tzinfo=UTC),
        _candles()[:4],
        provider=provider,
    )

    assert result.matched is False
    assert result.reason == "insufficient_video_candle_shapes"
    assert provider.calls == []
