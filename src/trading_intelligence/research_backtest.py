"""Small, deterministic OHLC research simulator with conservative fill assumptions.

Signals are observed at a candle close and execute no earlier than the next
bar open. This is a research harness, not a broker simulator or live executor.
"""

from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite
from typing import Any


class BacktestInputError(ValueError):
    """Raised when backtest inputs or cost assumptions are invalid."""


def _timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise BacktestInputError(f"{field} must be a non-empty ISO-8601 string.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise BacktestInputError(f"{field} must be ISO-8601.") from exc
    if parsed.tzinfo is None:
        raise BacktestInputError(f"{field} must include a timezone.")
    return parsed.astimezone(UTC)


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BacktestInputError(f"{field} must be numeric.")
    result = float(value)
    if not isfinite(result) or (positive and result <= 0):
        qualifier = "positive" if positive else "valid"
        raise BacktestInputError(f"{field} must be finite and {qualifier}.")
    return result


def run_ohlc_research_backtest(
    candles: list[dict[str, Any]],
    signals: list[dict[str, Any]],
    *,
    quantity: float = 1.0,
    spread_bps: float = 0.0,
    slippage_bps: float = 0.0,
    commission_bps: float = 0.0,
) -> dict[str, Any]:
    """Evaluate explicit stop/target hypotheses using next-open, one-position fills.

    A signal timestamp must exactly match a candle open-time; the entry is the
    following candle's open. If stop and target are both touched in one OHLC
    bar, stop wins (conservative ordering). Unclosed positions exit at final close.
    Costs are basis points applied to notional on each side of the trade.
    """
    if not isinstance(candles, list) or len(candles) < 2:
        raise BacktestInputError("At least two candles are required.")
    if not isinstance(signals, list):
        raise BacktestInputError("signals must be a list.")
    quantity = _number(quantity, "quantity", positive=True)
    spread_bps = _number(spread_bps, "spread_bps")
    slippage_bps = _number(slippage_bps, "slippage_bps")
    commission_bps = _number(commission_bps, "commission_bps")
    if min(spread_bps, slippage_bps, commission_bps) < 0:
        raise BacktestInputError("Trading costs cannot be negative.")
    normalized = []
    previous = None
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise BacktestInputError(f"candles[{index}] must be an object.")
        stamp = _timestamp(candle.get("timestamp"), f"candles[{index}].timestamp")
        if previous is not None and stamp <= previous:
            raise BacktestInputError("Candle timestamps must be strictly increasing.")
        previous = stamp
        row = {"timestamp": stamp}
        for field in ("open", "high", "low", "close"):
            row[field] = _number(candle.get(field), f"candles[{index}].{field}")
        if row["high"] < max(row["open"], row["close"], row["low"]):
            raise BacktestInputError(f"candles[{index}] has inconsistent OHLC.")
        if row["low"] > min(row["open"], row["close"], row["high"]):
            raise BacktestInputError(f"candles[{index}] has inconsistent OHLC.")
        normalized.append(row)

    by_timestamp = {row["timestamp"]: index for index, row in enumerate(normalized)}
    ordered_signals = []
    for index, signal in enumerate(signals):
        if not isinstance(signal, dict):
            raise BacktestInputError(f"signals[{index}] must be an object.")
        stamp = _timestamp(signal.get("timestamp"), f"signals[{index}].timestamp")
        if stamp not in by_timestamp or by_timestamp[stamp] >= len(normalized) - 1:
            raise BacktestInputError("Each signal must match a candle with a following entry bar.")
        direction = signal.get("direction")
        if direction not in {"long", "short"}:
            raise BacktestInputError(f"signals[{index}].direction must be long or short.")
        stop = _number(signal.get("stop_price"), f"signals[{index}].stop_price", positive=True)
        target = _number(
            signal.get("target_price"), f"signals[{index}].target_price", positive=True
        )
        ordered_signals.append((by_timestamp[stamp], direction, stop, target, signal))
    ordered_signals.sort(key=lambda item: item[0])

    trades = []
    next_available_index = 0
    half_spread = spread_bps / 20000
    slip = slippage_bps / 10000
    commission = commission_bps / 10000
    for signal_index, direction, stop, target, signal in ordered_signals:
        entry_index = signal_index + 1
        if entry_index < next_available_index:
            continue
        bar = normalized[entry_index]
        raw_entry = bar["open"]
        entry_cost = half_spread + slip
        entry = raw_entry * (1 + entry_cost if direction == "long" else 1 - entry_cost)
        if direction == "long" and not stop < entry < target:
            continue
        if direction == "short" and not target < entry < stop:
            continue

        exit_index = None
        raw_exit = None
        exit_reason = "end_of_data"
        for cursor in range(entry_index, len(normalized)):
            current = normalized[cursor]
            if direction == "long":
                stop_hit = current["low"] <= stop
                target_hit = current["high"] >= target
            else:
                stop_hit = current["high"] >= stop
                target_hit = current["low"] <= target
            if stop_hit:
                raw_exit = (
                    min(current["open"], stop)
                    if direction == "long"
                    else max(current["open"], stop)
                )
                exit_index, exit_reason = cursor, "stop"
                break
            if target_hit:
                raw_exit = target
                exit_index, exit_reason = cursor, "target"
                break
        if exit_index is None:
            exit_index = len(normalized) - 1
            raw_exit = normalized[-1]["close"]
        assert raw_exit is not None
        exit_cost = half_spread + slip
        exit_fill = raw_exit * (1 - exit_cost if direction == "long" else 1 + exit_cost)
        sign = 1.0 if direction == "long" else -1.0
        gross = (exit_fill - entry) * quantity * sign
        fees = (abs(entry * quantity) + abs(exit_fill * quantity)) * commission
        net = gross - fees
        trades.append(
            {
                "signal_timestamp": signal["timestamp"],
                "entry_timestamp": normalized[entry_index]["timestamp"].isoformat(),
                "exit_timestamp": normalized[exit_index]["timestamp"].isoformat(),
                "direction": direction,
                "entry_price": entry,
                "exit_price": exit_fill,
                "exit_reason": exit_reason,
                "quantity": quantity,
                "gross_pnl": gross,
                "costs": fees,
                "net_pnl": net,
                "source_id": signal.get("source_id"),
            }
        )
        next_available_index = exit_index + 1

    pnl_values = [trade["net_pnl"] for trade in trades]
    wins = [value for value in pnl_values if value > 0]
    losses = [value for value in pnl_values if value < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    equity = peak = drawdown = 0.0
    for value in pnl_values:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return {
        "schema_version": "ohlc_research_backtest_v1",
        "status": "research_only",
        "trade_count": len(trades),
        "net_pnl": sum(pnl_values),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": gross_profit / gross_loss if gross_loss else None,
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "expectancy_per_trade": sum(pnl_values) / len(trades) if trades else 0.0,
        "max_drawdown_absolute": drawdown,
        "cost_model_bps": {
            "spread": spread_bps,
            "slippage": slippage_bps,
            "commission": commission_bps,
        },
        "execution_policy": "signal_close_next_bar_open_stop_first_on_ambiguous_bar",
        "trades": trades,
        "limitations": [
            "Signals and stop/target levels must be defined before the signal candle closes.",
            (
                "OHLC cannot reveal intrabar order; stop is assumed first when both barriers "
                "are touched."
            ),
            (
                "No tick-level fills, partial fills, swap, financing, market impact or broker "
                "rules are modelled."
            ),
            "Fixed quantity is not risk-based position sizing.",
            "This is not evidence of future profitability or a live execution engine.",
        ],
    }


def walk_forward_research_evaluation(
    candles: list[dict[str, Any]],
    signals: list[dict[str, Any]],
    *,
    folds: int = 3,
    quantity: float = 1.0,
    spread_bps: float = 0.0,
    slippage_bps: float = 0.0,
    commission_bps: float = 0.0,
) -> dict[str, Any]:
    """Evaluate fixed, pre-specified signals over chronological expanding folds.

    This does not optimize parameters. Each test fold is strictly later than
    its training-history window; only signals inside the test window are run.
    A separate strategy-training process must not inspect a fold's test data.
    """
    if type(folds) is not int or not 2 <= folds <= 10:
        raise BacktestInputError("folds must be an integer between 2 and 10.")
    if not isinstance(candles, list) or len(candles) < (folds + 1) * 2:
        raise BacktestInputError("Not enough candles for the requested walk-forward folds.")
    if not isinstance(signals, list):
        raise BacktestInputError("signals must be a list.")
    test_size = (len(candles) - 2) // folds
    initial_train_size = len(candles) - test_size * folds
    reports = []
    all_trades = []
    for fold_index in range(folds):
        start = initial_train_size + fold_index * test_size
        end = len(candles) if fold_index == folds - 1 else start + test_size
        test_candles = candles[start:end]
        test_start = _timestamp(test_candles[0].get("timestamp"), "test_start")
        test_end = _timestamp(test_candles[-1].get("timestamp"), "test_end")
        fold_signals = [
            signal
            for signal in signals
            if isinstance(signal, dict)
            and test_start <= _timestamp(signal.get("timestamp"), "signal.timestamp") < test_end
        ]
        report = run_ohlc_research_backtest(
            test_candles,
            fold_signals,
            quantity=quantity,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            commission_bps=commission_bps,
        )
        reports.append(
            {
                "fold": fold_index + 1,
                "training_history_start": _timestamp(
                    candles[0]["timestamp"], "training_start"
                ).isoformat(),
                "training_history_end": _timestamp(
                    candles[start - 1]["timestamp"], "training_end"
                ).isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "trade_count": report["trade_count"],
                "net_pnl": report["net_pnl"],
                "profit_factor": report["profit_factor"],
                "win_rate": report["win_rate"],
                "max_drawdown_absolute": report["max_drawdown_absolute"],
            }
        )
        all_trades.extend(report["trades"])
    profits = [trade["net_pnl"] for trade in all_trades if trade["net_pnl"] > 0]
    losses = [trade["net_pnl"] for trade in all_trades if trade["net_pnl"] < 0]
    return {
        "schema_version": "walk_forward_research_v1",
        "status": "out_of_sample_research_only",
        "fold_count": folds,
        "total_oos_trade_count": len(all_trades),
        "total_oos_net_pnl": sum(trade["net_pnl"] for trade in all_trades),
        "aggregate_profit_factor": sum(profits) / abs(sum(losses)) if losses else None,
        "folds": reports,
        "trades": all_trades,
        "limitations": [
            "This evaluates fixed signals; it does not train or optimize a strategy.",
            "Signal generation and parameter selection must use training history only.",
            "Small samples and repeated experimentation can still overfit the research process.",
            (
                "No tick-level execution, financing, margin, portfolio exposure or broker "
                "rules are modelled."
            ),
        ],
    }


def evaluate_cost_sensitivity(
    candles: list[dict[str, Any]],
    signals: list[dict[str, Any]],
    *,
    scenarios: list[dict[str, float]],
    quantity: float = 1.0,
) -> dict[str, Any]:
    """Re-run a fixed signal set under explicit broker-cost scenarios."""
    if not isinstance(scenarios, list) or not scenarios:
        raise BacktestInputError("scenarios must be a non-empty list.")
    reports = []
    for index, scenario in enumerate(scenarios):
        if not isinstance(scenario, dict):
            raise BacktestInputError(f"scenarios[{index}] must be an object.")
        allowed = {"name", "spread_bps", "slippage_bps", "commission_bps"}
        if set(scenario) - allowed:
            raise BacktestInputError(f"scenarios[{index}] contains unsupported fields.")
        name = scenario.get("name", f"scenario_{index + 1}")
        if not isinstance(name, str) or not name.strip():
            raise BacktestInputError(f"scenarios[{index}].name must be a non-empty string.")
        result = run_ohlc_research_backtest(
            candles,
            signals,
            quantity=quantity,
            spread_bps=scenario.get("spread_bps", 0.0),
            slippage_bps=scenario.get("slippage_bps", 0.0),
            commission_bps=scenario.get("commission_bps", 0.0),
        )
        reports.append(
            {
                "name": name,
                "trade_count": result["trade_count"],
                "net_pnl": result["net_pnl"],
                "profit_factor": result["profit_factor"],
                "win_rate": result["win_rate"],
                "expectancy_per_trade": result["expectancy_per_trade"],
                "max_drawdown_absolute": result["max_drawdown_absolute"],
                "cost_model_bps": result["cost_model_bps"],
            }
        )
    return {
        "schema_version": "cost_sensitivity_v1",
        "status": "research_only",
        "scenario_count": len(reports),
        "reports": reports,
        "limitations": [
            "Cost assumptions are user-supplied scenarios, not verified broker quotes.",
            "All scenarios use identical fixed signals and OHLC fill assumptions.",
            "A profitable scenario does not imply live tradability.",
        ],
    }
