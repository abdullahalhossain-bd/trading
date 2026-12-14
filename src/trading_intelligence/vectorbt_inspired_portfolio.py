"""VectorBT-inspired multi-strategy portfolio analytics for offline research.

Strategies are evaluated as independent columns over the same OHLC timeline.
The existing conservative OHLC simulator remains the source of fill logic.
No third-party vectorbt dependency or broker execution is introduced.
"""
from __future__ import annotations

from datetime import UTC, datetime
from math import exp, isfinite, log, sqrt
from typing import Any

from trading_intelligence.research_backtest import (
    BacktestInputError,
    run_ohlc_research_backtest,
)


class PortfolioBatchError(ValueError):
    """Invalid multi-strategy portfolio batch input."""


def _finite_number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PortfolioBatchError(f"{field} must be numeric.")
    number = float(value)
    if not isfinite(number) or (positive and number <= 0):
        raise PortfolioBatchError(f"{field} must be finite and positive.")
    return number


def _utc_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise PortfolioBatchError(f"{field} must be an ISO-8601 timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PortfolioBatchError(f"{field} must be ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PortfolioBatchError(f"{field} must include a timezone.")
    return parsed.astimezone(UTC)


def _return_metrics(
    equity_values: list[float],
    benchmark_closes: list[float],
    *,
    periods_per_year: int | None,
) -> dict[str, Any]:
    returns = []
    previous = equity_values[0]
    for current in equity_values[1:]:
        returns.append(current / previous - 1.0 if previous > 0 else 0.0)
        previous = current

    peak = equity_values[0]
    max_drawdown = 0.0
    current_duration = 0
    max_drawdown_duration = 0
    for value in equity_values:
        peak = max(peak, value)
        drawdown = (peak - value) / peak if peak > 0 else 0.0
        max_drawdown = max(max_drawdown, drawdown)
        if drawdown > 0:
            current_duration += 1
            max_drawdown_duration = max(max_drawdown_duration, current_duration)
        else:
            current_duration = 0

    ending = equity_values[-1]
    total_return = ending / equity_values[0] - 1.0
    mean_return = sum(returns) / len(returns) if returns else 0.0
    variance = (
        sum((value - mean_return) ** 2 for value in returns) / (len(returns) - 1)
        if len(returns) > 1 else 0.0
    )
    volatility = sqrt(max(variance, 0.0))
    downside_deviation = (
        sqrt(sum(min(value, 0.0) ** 2 for value in returns) / len(returns))
        if returns else 0.0
    )
    annualized_return = None
    annualized_volatility = None
    sharpe = None
    sortino = None
    calmar = None
    if periods_per_year is not None and returns:
        elapsed_periods = len(returns)
        if ending > 0 and equity_values[0] > 0:
            log_growth = log(ending / equity_values[0])
            exponent = periods_per_year / elapsed_periods
            try:
                annualized_growth = exp(log_growth * exponent)
                if isfinite(annualized_growth):
                    annualized_return = annualized_growth - 1.0
            except OverflowError:
                annualized_return = None
        annualized_volatility = volatility * sqrt(periods_per_year)
        if volatility > 0:
            sharpe = mean_return / volatility * sqrt(periods_per_year)
        if downside_deviation > 0:
            sortino = mean_return / downside_deviation * sqrt(periods_per_year)
        if annualized_return is not None and max_drawdown > 0:
            calmar = annualized_return / max_drawdown

    benchmark_return = (
        benchmark_closes[-1] / benchmark_closes[0] - 1.0
        if benchmark_closes[0] > 0 else None
    )
    return {
        "total_return": total_return,
        "ending_equity": ending,
        "max_drawdown": max_drawdown,
        "max_drawdown_duration_bars": max_drawdown_duration,
        "period_return_volatility": volatility,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "benchmark_buy_and_hold_return": benchmark_return,
        "excess_return_vs_buy_and_hold": (
            total_return - benchmark_return if benchmark_return is not None else None
        ),
        "period_count": len(returns),
        "annualization_periods_per_year": periods_per_year,
        "metric_notes": (
            ["Annualized metrics omitted: pass periods_per_year for the candle timeframe."]
            if periods_per_year is None else []
        ),
    }


def run_portfolio_batch(
    candles: list[dict[str, Any]],
    strategies: list[dict[str, Any]],
    *,
    initial_cash: float = 1000.0,
    spread_bps: float = 0.0,
    slippage_bps: float = 0.0,
    commission_bps: float = 0.0,
    periods_per_year: int | None = None,
    max_strategies: int = 256,
) -> dict[str, Any]:
    """Compare independent strategy variants as labeled portfolio columns.

    Each strategy item requires a unique name and a precomputed signals list.
    Optional per-strategy cost and quantity fields override global defaults.
    Each variant receives its own independent initial cash; this is not a
    shared-cash multi-asset portfolio and does not compound position quantity.
    """
    if not isinstance(strategies, list) or not strategies:
        raise PortfolioBatchError("strategies must be a non-empty list.")
    if type(max_strategies) is not int or max_strategies < 1:
        raise PortfolioBatchError("max_strategies must be a positive integer.")
    if len(strategies) > max_strategies:
        raise PortfolioBatchError(f"strategies cannot exceed {max_strategies}.")
    initial_cash = _finite_number(initial_cash, "initial_cash", positive=True)
    defaults = {
        "quantity": 1.0,
        "spread_bps": spread_bps,
        "slippage_bps": slippage_bps,
        "commission_bps": commission_bps,
    }
    for key, value in defaults.items():
        defaults[key] = _finite_number(value, key)
        if key != "quantity" and defaults[key] < 0:
            raise PortfolioBatchError(f"{key} cannot be negative.")
    if defaults["quantity"] <= 0:
        raise PortfolioBatchError("quantity must be positive.")
    if periods_per_year is not None and (
        type(periods_per_year) is not int or periods_per_year < 2
    ):
        raise PortfolioBatchError("periods_per_year must be an integer >= 2 or None.")

    if not isinstance(candles, list) or len(candles) < 2:
        raise PortfolioBatchError("At least two candles are required.")
    timestamps = []
    closes = []
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise PortfolioBatchError(f"candles[{index}] must be an object.")
        timestamps.append(_utc_timestamp(candle.get("timestamp"), f"candles[{index}].timestamp"))
        closes.append(_finite_number(candle.get("close"), f"candles[{index}].close", positive=True))
    if any(
        right <= left
        for left, right in zip(timestamps, timestamps[1:], strict=False)
    ):
        raise PortfolioBatchError("Candle timestamps must be strictly increasing.")

    names = set()
    results = []
    comparison = []
    for index, strategy in enumerate(strategies):
        if not isinstance(strategy, dict):
            raise PortfolioBatchError(f"strategies[{index}] must be an object.")
        name = strategy.get("name")
        if not isinstance(name, str) or not name.strip():
            raise PortfolioBatchError(f"strategies[{index}].name must be non-empty.")
        if name in names:
            raise PortfolioBatchError(f"Duplicate strategy name: {name}")
        names.add(name)
        signals = strategy.get("signals")
        if not isinstance(signals, list):
            raise PortfolioBatchError(f"strategies[{index}].signals must be a list.")
        parameters = strategy.get("parameters", {})
        if not isinstance(parameters, dict):
            raise PortfolioBatchError(f"strategies[{index}].parameters must be an object.")

        config = dict(defaults)
        for key in config:
            if key in strategy:
                config[key] = _finite_number(strategy[key], f"strategies[{index}].{key}")
                if key != "quantity" and config[key] < 0:
                    raise PortfolioBatchError(f"strategies[{index}].{key} cannot be negative.")
        if config["quantity"] <= 0:
            raise PortfolioBatchError(f"strategies[{index}].quantity must be positive.")

        try:
            backtest = run_ohlc_research_backtest(
                candles,
                signals,
                quantity=config["quantity"],
                spread_bps=config["spread_bps"],
                slippage_bps=config["slippage_bps"],
                commission_bps=config["commission_bps"],
            )
        except BacktestInputError:
            raise
        except (TypeError, ValueError) as exc:
            raise PortfolioBatchError(f"Strategy {name} failed validation: {exc}") from exc

        realized_by_exit: dict[datetime, float] = {}
        for trade in backtest["trades"]:
            exit_stamp = _utc_timestamp(trade["exit_timestamp"], "trade.exit_timestamp")
            realized_by_exit[exit_stamp] = (
                realized_by_exit.get(exit_stamp, 0.0) + float(trade["net_pnl"])
            )
        cumulative_pnl = 0.0
        equity_curve = []
        equity_values = []
        for stamp, close in zip(timestamps, closes, strict=True):
            cumulative_pnl += realized_by_exit.get(stamp, 0.0)
            equity = initial_cash + cumulative_pnl
            equity_values.append(equity)
            equity_curve.append({
                "timestamp": stamp.isoformat(),
                "close": close,
                "realized_pnl": cumulative_pnl,
                "equity": equity,
            })

        metrics = _return_metrics(
            equity_values,
            closes,
            periods_per_year=periods_per_year,
        )
        result = {
            "name": name,
            "parameters": parameters,
            "status": "research_only",
            "trade_count": backtest["trade_count"],
            "metrics": metrics,
            "cost_model_bps": backtest["cost_model_bps"],
            "trades": backtest["trades"],
            "equity_curve": equity_curve,
            "execution_policy": backtest["execution_policy"],
        }
        results.append(result)
        comparison.append({
            "name": name,
            "parameters": parameters,
            "trade_count": backtest["trade_count"],
            "net_pnl": backtest["net_pnl"],
            "total_return": metrics["total_return"],
            "max_drawdown": metrics["max_drawdown"],
            "profit_factor": backtest["profit_factor"],
            "win_rate": backtest["win_rate"],
            "sharpe_ratio": metrics["sharpe_ratio"],
            "sortino_ratio": metrics["sortino_ratio"],
            "calmar_ratio": metrics["calmar_ratio"],
        })

    return {
        "schema_version": "vectorbt_inspired_portfolio_batch_v1",
        "status": "research_only",
        "strategy_count": len(results),
        "initial_cash_per_strategy": initial_cash,
        "capital_model": "independent_cash_per_strategy_no_shared_cash_no_compounding",
        "comparison": comparison,
        "portfolios": results,
        "safety": {
            "broker_connected": False,
            "orders_submitted_to_broker": False,
            "live_execution_enabled": False,
            "paper_execution_enabled": False,
            "execution_eligible": False,
        },
        "limitations": [
            (
                "This is a batch comparison adapter, not VectorBT "
                "and not a tick-level simulator."
            ),
            (
                "Each strategy is an independent portfolio "
                "with separate initial cash."
            ),
            (
                "Position quantity is fixed per strategy; "
                "cash constraints and compounding are not modelled."
            ),
            (
                "Only realized trade PnL is reflected in the equity curve; "
                "open-trade mark-to-market is not available."
            ),
            (
                "Benchmark is close-to-close buy-and-hold and excludes "
                "benchmark trading costs."
            ),
            (
                "Annualized metrics require an explicit periods_per_year "
                "matching the candle timeframe."
            ),
            (
                "Parameter variants must provide precomputed signals; "
                "this module does not optimize or generate signals."
            ),
        ],
    }
