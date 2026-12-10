from trading_intelligence.strategy_research_pipeline import build_strategy_research_package


def test_pipeline_reports_closed_bar_context_and_non_executable_hypotheses():
    candles = [
        {
            "timestamp": f"2026-01-01T00:{minute:02d}:00Z",
            "open": 100,
            "high": 102 + (minute % 2),
            "low": 98 - (minute % 2),
            "close": 100,
        }
        for minute in range(8)
    ]
    result = build_strategy_research_package(
        {"M1": candles},
        timeframe_seconds={"M1": 60},
        as_of_timestamp="2026-01-01T00:08:00Z",
        symbol="XAUUSD",
        source_id="mt5-export-1",
        left_bars=1,
        right_bars=1,
    )
    assert result["symbol"] == "XAUUSD"
    assert result["timeframes"]["M1"]["closed_candle_count"] == 8
    assert result["execution_eligible"] is False
    assert result["promotion_status"] == "human_review_required"
