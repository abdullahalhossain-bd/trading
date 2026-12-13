from trading_intelligence.strategy_research_pipeline import build_strategy_research_package


def test_pipeline_reports_closed_bar_context_and_non_executable_hypotheses():
    candles = [
        {
            "timestamp": f"2026-01-01T00:{minute:02d}:00Z",
            "open": 100,
            "high": 102 + (minute % 2),
            "low": 98 - (minute % 2),
            "close": 100,
            "tick_volume": 100 + minute,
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
    assert result["feature_engineering"]["backend"] == "freqtrade_inspired_causal_ohlcv_v1"
    assert result["feature_engineering"]["timeframes"]["M1"]["status"] == "warming_up"
    assert result["feature_engineering"]["timeframes"]["M1"]["rows"] is None
    assert result["execution_eligible"] is False
    assert result["promotion_status"] == "human_review_required"


def test_pipeline_can_include_feature_rows_for_model_research():
    candles = [
        {
            "timestamp": f"2026-01-01T00:{minute:02d}:00Z",
            "open": 100 + minute * 0.1,
            "high": 101 + minute * 0.1,
            "low": 99 + minute * 0.1,
            "close": 100.5 + minute * 0.1,
            "tick_volume": 100 + minute,
        }
        for minute in range(40)
    ]
    result = build_strategy_research_package(
        {"M1": candles},
        timeframe_seconds={"M1": 60},
        as_of_timestamp="2026-01-01T00:40:00Z",
        symbol="BTCUSDm",
        source_id="mt5-export-features",
        left_bars=1,
        right_bars=1,
        include_feature_rows=True,
    )
    feature_data = result["feature_engineering"]["timeframes"]["M1"]
    assert feature_data["status"] == "ready"
    assert len(feature_data["rows"]) == 40
    assert feature_data["causality"]["uses_future_candles"] is False
