import pytest

from trading_intelligence.research_backtest import run_ohlc_research_backtest


def _bars():
    return [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 100, "high": 102, "low": 99, "close": 101},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 101, "high": 106, "low": 100, "close": 105},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 105, "high": 108, "low": 104, "close": 107},
    ]


def test_signal_executes_only_at_next_bar_open_and_target_exit():
    result = run_ohlc_research_backtest(
        _bars(),
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "direction": "long",
                "stop_price": 98,
                "target_price": 104,
            }
        ],
    )
    trade = result["trades"][0]
    assert trade["entry_price"] == 101
    assert trade["exit_reason"] == "target"
    assert trade["exit_price"] == 104
    assert result["trade_count"] == 1


def test_stop_wins_when_stop_and_target_are_both_touched_in_same_bar():
    bars = _bars()
    bars[1] = {**bars[1], "low": 97, "high": 106}
    result = run_ohlc_research_backtest(
        bars,
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "direction": "long",
                "stop_price": 98,
                "target_price": 104,
            }
        ],
    )
    assert result["trades"][0]["exit_reason"] == "stop"


def test_costs_reduce_net_pnl_and_metrics_are_reported():
    signal = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "direction": "long",
            "stop_price": 98,
            "target_price": 104,
        }
    ]
    free = run_ohlc_research_backtest(_bars(), signal)
    charged = run_ohlc_research_backtest(
        _bars(), signal, spread_bps=2, slippage_bps=1, commission_bps=1
    )
    assert charged["net_pnl"] < free["net_pnl"]
    assert charged["trades"][0]["costs"] > 0
    assert charged["execution_policy"].startswith("signal_close_next_bar_open")


def test_backtest_rejects_signal_without_next_bar_and_naive_timestamp():
    with pytest.raises(ValueError, match="following entry bar"):
        run_ohlc_research_backtest(
            _bars(),
            [
                {
                    "timestamp": "2026-01-01T00:02:00Z",
                    "direction": "long",
                    "stop_price": 98,
                    "target_price": 104,
                }
            ],
        )
    with pytest.raises(ValueError, match="timezone"):
        run_ohlc_research_backtest(
            _bars(),
            [
                {
                    "timestamp": "2026-01-01T00:00:00",
                    "direction": "long",
                    "stop_price": 98,
                    "target_price": 104,
                }
            ],
        )
