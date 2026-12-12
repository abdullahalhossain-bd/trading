from trading_intelligence.market_data_import import audit_candle_series


def test_candle_gap_audit_reports_missing_intervals_without_synthetic_bars():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z"},
        {"timestamp": "2026-01-01T00:01:00Z"},
        {"timestamp": "2026-01-01T00:04:00Z"},
    ]
    result = audit_candle_series(candles, expected_interval_seconds=60)
    assert result["gap_count"] == 1
    assert result["estimated_missing_intervals"] == 2
    assert result["synthetic_bars_created"] == 0


def test_candle_gap_audit_requires_timezone_aware_timestamps():
    import pytest

    from trading_intelligence.market_data_import import MarketDataImportError

    with pytest.raises(MarketDataImportError, match="timezone"):
        audit_candle_series(
            [
                {"timestamp": "2026-01-01T00:00:00"},
                {"timestamp": "2026-01-01T00:01:00"},
            ],
            expected_interval_seconds=60,
        )
