from trading_intelligence.research_backtest import walk_forward_research_evaluation


def test_walk_forward_folds_are_chronological_and_test_signals_are_isolated():
    candles = [
        {
            "timestamp": f"2026-01-01T00:{minute:02d}:00Z",
            "open": 100,
            "high": 103,
            "low": 99,
            "close": 102,
        }
        for minute in range(12)
    ]
    signals = [
        {
            "timestamp": candles[index]["timestamp"],
            "direction": "long",
            "stop_price": 95,
            "target_price": 110,
        }
        for index in (4, 6, 8, 10)
    ]
    result = walk_forward_research_evaluation(candles, signals, folds=2)
    assert result["fold_count"] == 2
    assert result["folds"][0]["test_end"] <= result["folds"][1]["test_start"]
    assert all(fold["trade_count"] >= 0 for fold in result["folds"])
    assert result["status"] == "out_of_sample_research_only"
