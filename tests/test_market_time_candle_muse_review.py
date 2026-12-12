from __future__ import annotations

from datetime import UTC, datetime

import pytest

from trading_intelligence.video.market_time import (
    MarketTimeError,
    compare_axis_candidates_to_candle,
    match_historical_candle,
    resolve_frame_market_time,
)


def test_recording_timestamp_maps_frame_into_exchange_timezone() -> None:
    result = resolve_frame_market_time(
        frame_timestamp_ms=60_000,
        recording_started_at="2026-12-10T10:00:00+00:00",
        exchange_timezone="Asia/Dhaka",
    )

    assert result["status"] == "recording_time_based"
    assert result["market_time_exact"] is True
    assert result["frame_time_utc"] == "2026-12-10T10:01:00+00:00"
    assert result["frame_time_exchange"].endswith("+06:00")


def test_upload_time_is_not_used_unless_explicitly_allowed() -> None:
    unresolved = resolve_frame_market_time(
        frame_timestamp_ms=0,
        upload_published_at="2026-12-10T10:00:00Z",
        exchange_timezone="UTC",
    )
    proxy = resolve_frame_market_time(
        frame_timestamp_ms=0,
        upload_published_at="2026-12-10T10:00:00Z",
        exchange_timezone="UTC",
        allow_upload_time_proxy=True,
    )

    assert unresolved["status"] == "unresolved"
    assert proxy["status"] == "provisional_upload_time_proxy"
    assert proxy["market_time_exact"] is False


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(MarketTimeError, match="timezone offset"):
        resolve_frame_market_time(
            frame_timestamp_ms=0,
            recording_started_at="2026-12-10T10:00:00",
            exchange_timezone="UTC",
        )


def test_candle_match_requires_containing_interval_and_keeps_ocr_price_unchanged() -> None:
    candles = [
        {
            "open_time": "2026-12-10T09:55:00Z",
            "open": 4200,
            "high": 4210,
            "low": 4190,
            "close": 4205,
            "volume": 12,
        },
        {
            "open_time": "2026-12-10T10:00:00Z",
            "open": 4205,
            "high": 4215,
            "low": 4200,
            "close": 4210,
            "volume": 14,
        },
    ]
    match = match_historical_candle(
        candles,
        frame_time_utc="2026-12-10T10:01:00+00:00",
        timeframe_seconds=300,
    )
    candidates = [{"pixel_y": 200, "price": 4480, "confidence": 0.6}]
    enriched = compare_axis_candidates_to_candle(candidates, match)

    assert match["status"] == "matched"
    assert match["containing_candle_status"] == "forming_at_frame_time"
    assert match["previous_closed_candle"]["open_time"] == "2026-12-10T09:55:00Z"
    assert enriched[0]["price"] == 4480
    assert enriched[0]["market_context"] == "outside_previous_closed_candle_range"
    assert enriched[0]["market_context_reference"] == "previous_closed_candle"
    assert enriched[0]["market_context_is_not_ground_truth"] is True


def test_no_candle_is_returned_for_time_outside_all_intervals() -> None:
    result = match_historical_candle(
        [],
        frame_time_utc=datetime(2026, 12, 10, tzinfo=UTC).isoformat(),
        timeframe_seconds=60,
    )
    assert result["status"] == "not_found"


def test_previous_closed_candle_is_used_when_containing_candle_is_missing() -> None:
    candle = {
        "open_time": "2026-12-10T09:55:00Z",
        "open": 4200,
        "high": 4210,
        "low": 4190,
        "close": 4205,
        "volume": 12,
    }
    match = match_historical_candle(
        [candle],
        frame_time_utc="2026-12-10T10:01:00+00:00",
        timeframe_seconds=300,
    )
    enriched = compare_axis_candidates_to_candle(
        [{"price": 4480}],
        match,
    )

    assert match["status"] == "matched_previous_closed_only"
    assert enriched[0]["market_context"] == "outside_previous_closed_candle_range"



def test_duplicate_containing_candles_fail_closed_as_ambiguous() -> None:
    candle = {
        "open_time": "2026-12-10T10:00:00Z",
        "open": 4205,
        "high": 4215,
        "low": 4200,
        "close": 4210,
        "volume": 14,
    }
    result = match_historical_candle(
        [candle, {**candle, "close": 4208}],
        frame_time_utc="2026-12-10T10:01:00Z",
        timeframe_seconds=300,
    )

    assert result["status"] == "ambiguous"
    assert result["reason"] == "duplicate_or_overlapping_containing_candles"
    assert result["market_time_verified"] is False


def test_duplicate_prior_closed_candles_fail_closed_as_ambiguous() -> None:
    candle = {
        "open_time": "2026-12-10T09:55:00Z",
        "open": 4200,
        "high": 4210,
        "low": 4190,
        "close": 4205,
        "volume": 12,
    }
    result = match_historical_candle(
        [candle, candle.copy()],
        frame_time_utc="2026-12-10T10:01:00Z",
        timeframe_seconds=300,
    )

    assert result["status"] == "ambiguous"
    assert result["reason"] == "duplicate_prior_closed_candles"
    assert result["market_time_verified"] is False


@pytest.mark.parametrize("timeframe_seconds", [True, 0, -60, 1.5])
def test_candle_match_rejects_invalid_timeframe_seconds(timeframe_seconds) -> None:
    with pytest.raises(MarketTimeError, match="positive integer"):
        match_historical_candle(
            [],
            frame_time_utc="2026-12-10T10:01:00Z",
            timeframe_seconds=timeframe_seconds,
        )



def test_overlapping_containing_candle_intervals_fail_closed() -> None:
    first = {
        "open_time": "2026-12-10T10:00:00Z",
        "open": 4200,
        "high": 4210,
        "low": 4190,
        "close": 4205,
        "volume": 10,
    }
    second = {
        **first,
        "open_time": "2026-12-10T10:01:00Z",
        "close": 4206,
    }
    result = match_historical_candle(
        [first, second],
        frame_time_utc="2026-12-10T10:02:00Z",
        timeframe_seconds=300,
    )

    assert result["status"] == "ambiguous"
    assert result["reason"] == "overlapping_containing_candles"
