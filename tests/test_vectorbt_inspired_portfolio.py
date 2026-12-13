import pytest

from trading_intelligence.vectorbt_inspired_portfolio import (
    PortfolioBatchError,
    run_portfolio_batch,
)


def _candles():
    return [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 100, "high": 102, "low": 99, "close": 101},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 101, "high": 106, "low": 100, "close": 105},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 105, "high": 108, "low": 104, "close": 107},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 107, "high": 109, "low": 106, "close": 108},
    ]


def _signals():
    return [{
        "timestamp": "2026-01-01T00:00:00Z",
        "direction": "long",
        "stop_price": 98,
        "target_price": 104,
    }]


def test_batch_compares_labeled_strategy_columns_and_builds_equity_curves():
    result = run_portfolio_batch(
        _candles(),
        [
            {"name": "baseline", "signals": _signals(), "parameters": {"lookback": 10}},
            {
                "name": "higher_cost",
                "signals": _signals(),
                "parameters": {"lookback": 20},
                "spread_bps": 4,
                "commission_bps": 2,
            },
        ],
        initial_cash=500,
        periods_per_year=525600,
    )
    assert result["strategy_count"] == 2
    assert result["portfolios"][0]["metrics"]["ending_equity"] == 503
    assert result["portfolios"][0]["metrics"]["max_drawdown"] == 0
    assert result["portfolios"][1]["metrics"]["ending_equity"] < 503
    assert len(result["portfolios"][0]["equity_curve"]) == len(_candles())
    assert result["safety"]["live_execution_enabled"] is False
    assert result["portfolios"][0]["parameters"] == {"lookback": 10}


def test_batch_rejects_duplicate_names_bad_annualization_and_invalid_cash():
    with pytest.raises(PortfolioBatchError, match="Duplicate strategy name"):
        run_portfolio_batch(
            _candles(),
            [{"name": "same", "signals": []}, {"name": "same", "signals": []}],
        )
    with pytest.raises(PortfolioBatchError, match="periods_per_year"):
        run_portfolio_batch(_candles(), [{"name": "one", "signals": []}], periods_per_year=1)
    with pytest.raises(PortfolioBatchError, match="initial_cash"):
        run_portfolio_batch(_candles(), [{"name": "one", "signals": []}], initial_cash=0)


def test_batch_requires_unique_candle_times_and_strategy_signal_schema():
    bars = _candles()
    bars[1] = {**bars[1], "timestamp": bars[0]["timestamp"]}
    with pytest.raises(PortfolioBatchError, match="strictly increasing"):
        run_portfolio_batch(bars, [{"name": "one", "signals": []}])
    with pytest.raises(PortfolioBatchError, match="signals"):
        run_portfolio_batch(_candles(), [{"name": "one"}])
