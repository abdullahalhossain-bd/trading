from __future__ import annotations

import pytest

from trading_intelligence.market_data_bundle import (
    MarketDataBundleError,
    build_multi_timeframe_bundle,
)


def _imported(*timestamps: str, timezone: str = "Etc/UTC") -> dict:
    candles = [
        {
            "timestamp": timestamp,
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
        }
        for timestamp in timestamps
    ]
    return {
        "schema_version": "broker_ohlc_v1",
        "broker_timezone": timezone,
        "candle_count": len(candles),
        "candles": candles,
    }


def test_builds_bundle_expected_by_strategy_research_cli() -> None:
    m5 = _imported("2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z")
    h1 = _imported("2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z")

    result = build_multi_timeframe_bundle(
        {"M5": m5, "H1": h1},
        timeframe_seconds={"M5": 300, "H1": 3600},
        symbol="xauusd",
        source_id="broker-demo",
    )

    assert result["schema_version"] == "market_data_bundle_v1"
    assert result["symbol"] == "XAUUSD"
    assert set(result["candles_by_timeframe"]) == {"M5", "H1"}
    assert result["timeframe_seconds"] == {"M5": 300, "H1": 3600}
    assert result["data_quality"]["M5"]["synthetic_bars_created"] == 0


def test_rejects_mismatched_timeframe_keys() -> None:
    with pytest.raises(MarketDataBundleError, match="identical keys"):
        build_multi_timeframe_bundle(
            {"M5": _imported("2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z")},
            timeframe_seconds={"M1": 60},
            symbol="XAUUSD",
            source_id="feed",
        )


def test_rejects_non_utc_timestamps() -> None:
    imported = _imported("2026-01-01T00:00:00+01:00", "2026-01-01T00:05:00+01:00")
    with pytest.raises(MarketDataBundleError, match="must be UTC"):
        build_multi_timeframe_bundle(
            {"M5": imported},
            timeframe_seconds={"M5": 300},
            symbol="XAUUSD",
            source_id="feed",
        )


def test_rejects_different_declared_broker_timezones() -> None:
    imports = {
        "M5": _imported("2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z"),
        "H1": _imported(
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            timezone="Asia/Dubai",
        ),
    }
    with pytest.raises(MarketDataBundleError, match="different broker timezones"):
        build_multi_timeframe_bundle(
            imports,
            timeframe_seconds={"M5": 300, "H1": 3600},
            symbol="XAUUSD",
            source_id="feed",
        )


def test_rejects_candle_count_mismatch() -> None:
    imported = _imported("2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z")
    imported["candle_count"] = 3
    with pytest.raises(MarketDataBundleError, match="candle_count"):
        build_multi_timeframe_bundle(
            {"M5": imported},
            timeframe_seconds={"M5": 300},
            symbol="XAUUSD",
            source_id="feed",
        )
