from trading_intelligence.strategy_research import (
    analyze_multi_timeframe_structure,
    extract_strategy_hypotheses,
)


def _bars(prefix, count=5):
    return [
        {
            "timestamp": f"2026-01-01T00:{minute:02d}:00Z",
            "open": 10,
            "high": 12 if minute == 1 else 11,
            "low": 8 if minute == 2 else 9,
            "close": 10,
        }
        for minute in range(prefix, prefix + count)
    ]


def test_multi_timeframe_excludes_unclosed_higher_timeframe_bar():
    bars = _bars(0, 6)
    higher_bars = [
        {**bars[0], "timestamp": "2026-01-01T00:00:00Z"},
        {**bars[1], "timestamp": "2026-01-01T00:05:00Z"},
    ]
    result = analyze_multi_timeframe_structure(
        {"M1": bars, "M5": higher_bars},
        timeframe_seconds={"M1": 60, "M5": 300},
        as_of_timestamp="2026-01-01T00:06:00Z",
        left_bars=1,
        right_bars=1,
    )
    assert result["timeframes"]["M1"]["closed_candle_count"] == 6
    assert result["timeframes"]["M1"]["excluded_unclosed_count"] == 0
    assert result["timeframes"]["M5"]["closed_candle_count"] == 1
    assert result["timeframes"]["M5"]["status"] == "insufficient_confirmed_history"


def test_multi_timeframe_rejects_naive_as_of_timestamp():
    import pytest

    with pytest.raises(ValueError, match="timezone"):
        analyze_multi_timeframe_structure(
            {"M1": _bars(0)},
            timeframe_seconds={"M1": 60},
            as_of_timestamp="2026-01-01T00:06:00",
            left_bars=1,
            right_bars=1,
        )


def test_strategy_hypothesis_requires_ordered_opposing_side_sequence():
    analysis = {
        "inducement_sequences": [
            {
                "inducement_side": "sell_side",
                "direction": "bullish",
                "sweep_index": 3,
                "displacement_index": 4,
                "structure_break_index": 5,
                "structure_event_type": "BOS",
                "sweep_pool_id": "sell_side_1",
                "sweep_timestamp": "2026-01-01T00:03:00Z",
                "displacement_timestamp": "2026-01-01T00:04:00Z",
                "structure_break_timestamp": "2026-01-01T00:05:00Z",
                "bars_from_sweep_to_break": 2,
                "status": "candidate_sequence",
            },
            {
                "inducement_side": "buy_side",
                "direction": "bullish",
                "status": "candidate_sequence",
            },
        ]
    }
    result = extract_strategy_hypotheses(
        analysis, source_id="video-1", symbol="XAUUSD", timeframe="M5"
    )
    assert result["hypothesis_count"] == 1
    hypothesis = result["hypotheses"][0]
    assert hypothesis["direction"] == "bullish"
    assert len(hypothesis["conditions"]) == 3
    assert hypothesis["status"] == "unvalidated_strategy_hypothesis"
    assert result["promotion_status"] == "human_review_required"



def test_video_strategy_report_stays_research_only_without_verified_market_evidence():
    from trading_intelligence.video.strategy_research import build_strategy_research_report

    ledger = {
        "schema_version": "video_observation_ledger_v1",
        "records": [
            {
                "modality": "speech",
                "timestamp_ms": 1000,
                "end_ms": 2500,
                "evidence": {"text": "Gold buy entry with stop loss and support", "language": "en"},
            },
            {
                "modality": "ocr",
                "timestamp_ms": 3000,
                "end_ms": 3000,
                "evidence": {
                    "price_axis_calibration": {"status": "calibrated_needs_visual_review"}
                },
            },
            {
                "modality": "visual",
                "timestamp_ms": 4000,
                "end_ms": 4000,
                "evidence": {"zone": {"kind": "support"}},
            },
        ],
    }
    report = build_strategy_research_report(ledger, video_id=3)
    assert report["status"] == "research_only"
    assert report["transcript_analysis"]["candidate_count"] == 1
    assert report["chart_evidence"]["zone_observation_count"] == 1
    assert report["readiness"]["ready_for_backtest"] is False
    assert report["readiness"]["gates"]["market_time_mapping"].startswith("blocked")
    assert report["safety"]["orders_created"] is False
    assert report["safety"]["live_execution_enabled"] is False


def test_video_strategy_report_rejects_invalid_input():
    import pytest
    from trading_intelligence.video.strategy_research import build_strategy_research_report

    with pytest.raises(ValueError):
        build_strategy_research_report({}, video_id=3)
    with pytest.raises(ValueError):
        build_strategy_research_report({"records": []}, video_id=0)
