from datetime import datetime, timedelta, timezone

from trading_intelligence.video.market_structure_context import analyze_frame_market_structure


def _candles(count=21):
    start = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    rows = []
    for index in range(count):
        base = 4200 + (index % 5) * 2
        rows.append(
            {
                "open_time": (start + timedelta(minutes=index)).isoformat(),
                "open": base,
                "high": base + 4,
                "low": base - 4,
                "close": base + (1 if index % 2 else -1),
                "volume": 10,
            }
        )
    return rows


def test_structure_context_excludes_forming_candle_and_marks_provisional_time():
    result = analyze_frame_market_structure(
        _candles(),
        frame_time_utc="2026-12-10T10:20:00+00:00",
        timeframe_seconds=60,
        market_time_exact=False,
    )

    assert result["status"] == "analyzed"
    assert result["closed_candle_count"] == 20
    assert result["excluded_unclosed_count"] == 1
    assert result["last_closed_candle_timestamp"] == "2026-12-10T10:19:00+00:00"
    assert result["market_time_exact"] is False
    assert result["safety"]["only_fully_closed_candles_used"] is True
    assert result["safety"]["future_candles_used"] is False
    assert "MSS" in result["knowledge_references"]


def test_premium_discount_requires_explicit_dealing_range():
    result = analyze_frame_market_structure(
        _candles(20),
        frame_time_utc="2026-12-10T10:20:00+00:00",
        timeframe_seconds=60,
        dealing_range={"high": 4300, "low": 4100, "source": "human_reviewed"},
    )

    assert result["premium_discount"]["status"] == "calculated_from_explicit_range"
    assert result["premium_discount"]["equilibrium_50_percent"] == 4200
    assert result["premium_discount"]["location"] in {"premium", "discount", "equilibrium"}


def test_structure_context_reports_insufficient_history():
    result = analyze_frame_market_structure(
        _candles(5),
        frame_time_utc="2026-12-10T10:05:00+00:00",
        timeframe_seconds=60,
    )

    assert result["status"] == "insufficient_closed_candle_history"
    assert result["required_minimum"] == 7


def test_fibonacci_levels_require_explicit_swing_anchors():
    result = analyze_frame_market_structure(
        _candles(20),
        frame_time_utc="2026-12-10T10:20:00+00:00",
        timeframe_seconds=60,
        fibonacci_anchors={
            "anchor_a_price": 4100,
            "anchor_b_price": 4300,
            "ratios": [0.5, 0.618, 0.786],
            "source": "human_reviewed_chart_anchors",
        },
    )

    assert result["fibonacci"]["status"] == "calculated_from_explicit_anchors"
    assert [item["price"] for item in result["fibonacci"]["levels"]] == [
        4200,
        4223.6,
        4257.2,
    ]
    assert result["fibonacci"]["requires_visual_review"] is True
