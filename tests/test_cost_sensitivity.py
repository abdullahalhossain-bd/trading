from trading_intelligence.research_backtest import evaluate_cost_sensitivity


def test_cost_sensitivity_compares_same_signals_under_multiple_costs():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 100, "high": 102, "low": 99, "close": 101},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 101, "high": 106, "low": 100, "close": 105},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 105, "high": 108, "low": 104, "close": 107},
    ]
    signals = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "direction": "long",
            "stop_price": 98,
            "target_price": 104,
        }
    ]
    result = evaluate_cost_sensitivity(
        candles,
        signals,
        scenarios=[
            {"name": "zero_cost"},
            {"name": "high_cost", "spread_bps": 10, "slippage_bps": 5, "commission_bps": 5},
        ],
    )
    assert result["scenario_count"] == 2
    assert result["reports"][1]["net_pnl"] < result["reports"][0]["net_pnl"]
