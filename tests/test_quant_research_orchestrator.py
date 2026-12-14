from trading_intelligence.quant_research_orchestrator import (
    QuantResearchOrchestrationError,
    run_quant_research_orchestration,
)


def _candles(count=48):
    rows = []
    for minute in range(count):
        opening = 100.0 + minute
        rows.append({
            "timestamp": f"2026-01-01T00:{minute:02d}:00Z",
            "open": opening,
            "high": opening + 2.0,
            "low": opening - 1.0,
            "close": opening + 1.0,
            "tick_volume": 100 + minute,
        })
    return rows


def _candidates():
    candles = _candles()
    signals = []
    for index in (3, 6, 9, 12, 15, 18, 22, 25, 28, 31, 34, 37, 40, 43):
        next_open = candles[index + 1]["open"]
        signals.append({
            "timestamp": candles[index]["timestamp"],
            "direction": "long",
            "stop_price": next_open - 3.0,
            "target_price": next_open + 0.5,
        })
    return [
        {"name": "baseline", "parameters": {"variant": "a"}, "signals": signals},
        {
            "name": "higher_cost_variant",
            "parameters": {"variant": "b"},
            "signals": signals,
        },
    ]


def _run(**overrides):
    args = {
        "candles_by_timeframe": {"M1": _candles()},
        "timeframe_seconds": {"M1": 60},
        "execution_timeframe": "M1",
        "as_of_timestamp": "2026-01-01T01:00:00Z",
        "symbol": "BTCUSDm",
        "source_id": "fixture-mt5-export",
        "candidates": _candidates(),
        "market_time_verified": False,
        "cost_scenarios": [
            {"name": "base", "spread_bps": 1, "slippage_bps": 1, "commission_bps": 1},
            {"name": "stress", "spread_bps": 4, "slippage_bps": 3, "commission_bps": 2},
        ],
        "folds": 2,
        "bootstrap_runs": 100,
        "minimum_oos_trades": 1,
        "seed": 9,
    }
    args.update(overrides)
    return run_quant_research_orchestration(**args)


def test_orchestrator_composes_context_portfolio_oos_cost_and_safety_reports():
    result = _run()
    assert result["status"] == "completed_research_only"
    assert result["experiment"]["symbol"] == "BTCUSDm"
    assert result["market_context"]["execution_eligible"] is False
    assert result["portfolio_comparison"]["strategy_count"] == 2
    assert len(result["walk_forward_and_monte_carlo"]["reports"]) == 2
    assert all(
        item["status"] == "completed"
        for item in result["walk_forward_and_monte_carlo"]["reports"]
    )
    assert all(
        item["status"] == "completed_full_history_sensitivity"
        for item in result["cost_sensitivity"]["reports"]
    )
    assert result["bull_bear_market_review"]["status"] == "blocked_unverified_market_time"
    assert result["safety"]["live_execution_enabled"] is False
    assert result["human_review"]["automatic_promotion"] is False


def test_orchestrator_excludes_unclosed_candles_before_all_downstream_steps():
    candles = _candles()
    candles[-1]["is_closed"] = False
    result = _run(candles_by_timeframe={"M1": candles})
    assert result["experiment"]["closed_candle_counts"]["M1"] == len(candles) - 1
    assert result["experiment"]["excluded_candle_counts"]["M1"] == 1


def test_orchestrator_runs_bull_bear_only_when_verified_clock_is_explicit():
    result = _run(market_time_verified=True)
    assert result["bull_bear_market_review"]["status"] in {
        "completed_needs_review",
        "blocked_insufficient_mt5_candles",
    }
    assert result["bull_bear_market_review"]["safety"]["live_execution_enabled"] is False


def test_orchestrator_rejects_duplicate_candidates_and_missing_timeframe():
    args = {
        "candles_by_timeframe": {"M1": _candles()},
        "timeframe_seconds": {"M1": 60},
        "execution_timeframe": "M1",
        "as_of_timestamp": "2026-01-01T01:00:00Z",
        "symbol": "BTCUSDm",
        "source_id": "fixture",
        "candidates": _candidates(),
    }
    duplicate = [args["candidates"][0], args["candidates"][0]]
    try:
        run_quant_research_orchestration(**{**args, "candidates": duplicate})
        raise AssertionError("expected duplicate candidate validation")
    except QuantResearchOrchestrationError as exc:
        assert "unique" in str(exc)
    try:
        run_quant_research_orchestration(**{**args, "execution_timeframe": "M5"})
        raise AssertionError("expected timeframe validation")
    except QuantResearchOrchestrationError as exc:
        assert "execution_timeframe" in str(exc)
