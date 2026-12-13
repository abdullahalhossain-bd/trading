import copy

import pytest

from trading_intelligence.research_robustness import (
    RobustnessInputError,
    bootstrap_trade_robustness,
    evaluate_strategy_robustness,
)


def _trades():
    return [
        {"net_pnl": 4.0},
        {"net_pnl": -2.0},
        {"net_pnl": 3.0},
        {"net_pnl": -1.0},
        {"net_pnl": 2.0},
    ]


def _candles():
    rows = []
    for minute in range(30):
        price = 100.0 + minute * 0.2
        rows.append({
            "timestamp": f"2026-01-01T00:{minute:02d}:00Z",
            "open": price,
            "high": price + 1.0,
            "low": price - 1.0,
            "close": price + 0.2,
        })
    return rows


def _signals():
    return [
        {
            "timestamp": _candles()[index]["timestamp"],
            "direction": "long",
            "stop_price": 90.0,
            "target_price": 120.0,
        }
        for index in (3, 7, 11, 15, 19, 23, 26)
    ]


def test_block_bootstrap_is_reproducible_and_reports_distribution():
    first = bootstrap_trade_robustness(_trades(), simulations=200, block_size=2, seed=7)
    second = bootstrap_trade_robustness(_trades(), simulations=200, block_size=2, seed=7)
    assert first == second
    assert first["status"] == "completed"
    assert first["trade_count"] == 5
    assert 0 <= first["probability_positive_total_pnl"] <= 1
    assert first["max_drawdown_absolute_percentiles"]["p95"] >= 0


def test_bootstrap_empty_trades_and_invalid_block_size():
    assert bootstrap_trade_robustness([], simulations=100)["status"] == "insufficient_trades"
    with pytest.raises(RobustnessInputError, match="block_size"):
        bootstrap_trade_robustness(_trades(), simulations=100, block_size=9)


def test_strategy_robustness_fingerprints_data_and_keeps_execution_disabled():
    candles = _candles()
    signals = _signals()
    before = copy.deepcopy(candles)
    result = evaluate_strategy_robustness(
        candles,
        [{"name": "baseline", "signals": signals, "parameters": {"rr": 2}}],
        folds=2,
        bootstrap_runs=100,
        minimum_oos_trades=1,
    )
    assert result["candidate_count"] == 1
    candidate = result["candidates"][0]
    assert candidate["status"] == "reviewable_research_candidate"
    assert len(result["data_fingerprint_sha256"]) == 64
    assert len(candidate["experiment_fingerprint"]) == 64
    assert result["safety"]["live_execution_enabled"] is False
    assert result["promotion_policy"]["automatic_promotion"] is False
    assert candles == before


def test_candidate_with_too_few_oos_trades_is_not_reviewable():
    result = evaluate_strategy_robustness(
        _candles(),
        [{"name": "empty", "signals": []}],
        folds=2,
        bootstrap_runs=100,
        minimum_oos_trades=3,
    )
    assert result["candidates"][0]["status"] == "insufficient_oos_trades"
    assert result["candidates"][0]["monte_carlo"]["status"] == "insufficient_trades"


def test_duplicate_candidate_names_are_rejected():
    with pytest.raises(RobustnessInputError, match="Duplicate candidate"):
        evaluate_strategy_robustness(
            _candles(),
            [{"name": "same", "signals": []}, {"name": "same", "signals": []}],
            folds=2,
            bootstrap_runs=100,
        )
