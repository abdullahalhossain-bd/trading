from datetime import UTC, datetime

import pytest

from trading_intelligence.market_data.gaps import (
    find_candle_gaps,
    is_expected_bar_open,
)


def bar(timestamp):
    return {"timestamp": timestamp}


def test_continuous_calendar_reports_missing_intraday_bar():
    candles = [
        bar(datetime(2026, 12, 8, 10, 0, tzinfo=UTC)),
        bar(datetime(2026, 12, 8, 10, 10, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(candles, timeframe="M5", calendar="continuous")
    assert gaps[0]["missing_count"] == 1
    assert gaps[0]["missing_timestamps"] == ["2026-12-08T10:05:00+00:00"]


def test_weekday_calendar_skips_weekend_bars():
    candles = [
        bar(datetime(2026, 12, 11, 23, 55, tzinfo=UTC)),
        bar(datetime(2026, 12, 14, 0, 0, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(candles, timeframe="M5", calendar="weekdays")
    assert gaps == []


def test_weekday_calendar_still_reports_gaps_during_week():
    candles = [
        bar(datetime(2026, 12, 8, 10, 0, tzinfo=UTC)),
        bar(datetime(2026, 12, 8, 10, 15, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(candles, timeframe="M5", calendar="weekdays")
    assert gaps[0]["missing_count"] == 2


def test_exness_calendar_skips_daily_session_break():
    candles = [
        bar(datetime(2026, 12, 8, 21, 55, tzinfo=UTC)),
        bar(datetime(2026, 12, 8, 23, 0, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(candles, timeframe="M5", calendar="exness_xauusd")
    assert gaps == []


def test_exness_calendar_reports_missing_candle_during_open_session():
    candles = [
        bar(datetime(2026, 12, 8, 19, 15, tzinfo=UTC)),
        bar(datetime(2026, 12, 8, 19, 25, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(candles, timeframe="M5", calendar="exness_xauusd")
    assert len(gaps) == 1
    assert gaps[0]["missing_count"] == 1
    assert gaps[0]["missing_timestamps"] == ["2026-12-08T19:20:00+00:00"]


def test_exness_calendar_reports_sunday_reopen_bars_after_weekend():
    candles = [
        bar(datetime(2026, 12, 11, 21, 55, tzinfo=UTC)),
        bar(datetime(2026, 12, 14, 0, 0, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(candles, timeframe="M5", calendar="exness_xauusd")
    assert len(gaps) == 1
    assert gaps[0]["missing_count"] == 11
    assert gaps[0]["missing_timestamps"][0] == "2026-12-13T23:05:00+00:00"
    assert gaps[0]["missing_timestamps"][-1] == "2026-12-13T23:55:00+00:00"


def test_exness_calendar_skips_friday_close_until_sunday_reopen():
    candles = [
        bar(datetime(2026, 12, 11, 21, 55, tzinfo=UTC)),
        bar(datetime(2026, 12, 13, 23, 5, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(candles, timeframe="M5", calendar="exness_xauusd")
    assert gaps == []


def test_exness_calendar_applies_sunday_session_start():
    assert not is_expected_bar_open(
        datetime(2026, 12, 13, 23, 0, tzinfo=UTC),
        calendar="exness_xauusd",
    )
    assert is_expected_bar_open(
        datetime(2026, 12, 13, 23, 5, tzinfo=UTC),
        calendar="exness_xauusd",
    )


def test_unknown_timeframe_is_rejected():
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        find_candle_gaps([], timeframe="Q1", calendar="continuous")


def test_unknown_calendar_is_rejected():
    with pytest.raises(ValueError, match="Unsupported market calendar"):
        find_candle_gaps([], timeframe="M5", calendar="invalid")


def test_missing_count_is_total_when_timestamps_are_truncated():
    candles = [
        bar(datetime(2026, 12, 8, 10, 0, tzinfo=UTC)),
        bar(datetime(2026, 12, 8, 11, 0, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(
        candles, timeframe="M5", calendar="continuous", max_reported=3
    )
    assert gaps[0]["missing_count"] == 11
    assert len(gaps[0]["missing_timestamps"]) == 3
    assert gaps[0]["truncated"] is True


def test_missing_count_is_exact_at_reporting_limit():
    candles = [
        bar(datetime(2026, 12, 8, 10, 0, tzinfo=UTC)),
        bar(datetime(2026, 12, 8, 10, 20, tzinfo=UTC)),
    ]
    gaps = find_candle_gaps(
        candles, timeframe="M5", calendar="continuous", max_reported=3
    )
    assert gaps[0]["missing_count"] == 3
    assert len(gaps[0]["missing_timestamps"]) == 3
    assert gaps[0]["truncated"] is False
