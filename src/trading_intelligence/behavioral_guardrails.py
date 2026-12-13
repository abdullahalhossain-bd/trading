"""Research-only comparison of raw and behaviorally guarded signals.

Cooldown and loss-streak decisions use the corresponding raw-baseline trade
outcomes. This makes the comparison deterministic, but is not a live adaptive
execution simulation.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

SESSION_WINDOWS_UTC: dict[str, tuple[int, int]] = {
    "asian": (0, 7),
    "london": (7, 16),
    "new_york": (12, 21),
    "ny": (12, 21),
}


def _utc_timestamp(signal: dict[str, Any]) -> datetime:
    value = signal.get("timestamp") or signal.get("open_time")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Every signal needs an ISO-8601 timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Signal timestamp must be ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Signal timestamp must include a timezone.")
    return parsed.astimezone(UTC)


def _count_skip_reasons(items: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        reason = str(item.get("skip_reason", "unknown"))
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def apply_behavioral_guardrails(
    signals: list[dict[str, Any]],
    compiled_rule: dict[str, Any],
    baseline_outcomes: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter chronologically ordered signals using explicit rule guardrails."""
    allowed = compiled_rule.get("allowed_sessions") or []
    guardrails = compiled_rule.get("behavioral_guardrails") or {}
    cooldown = guardrails.get("post_loss_cooldown_candles", 0)
    max_losses = guardrails.get("max_consecutive_losses_per_session")
    require_close = bool(guardrails.get("require_candle_close_confirmation", False))
    preferred_styles = compiled_rule.get("preferred_setup_styles") or []
    if type(cooldown) is not int or cooldown < 0:
        raise ValueError("post_loss_cooldown_candles must be a non-negative integer.")
    if max_losses is not None and (type(max_losses) is not int or max_losses < 1):
        raise ValueError("max_consecutive_losses_per_session must be a positive integer.")
    if not isinstance(allowed, list) or any(not isinstance(x, str) for x in allowed):
        raise ValueError("allowed_sessions must be a list of session names.")
    unknown = sorted({x.strip().lower() for x in allowed} - set(SESSION_WINDOWS_UTC))
    if unknown:
        raise ValueError(f"Unsupported UTC session names: {', '.join(unknown)}")

    parsed = [(_utc_timestamp(signal), index, signal) for index, signal in enumerate(signals)]
    parsed.sort(key=lambda item: (item[0], item[1]))
    filtered: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    cooldown_remaining = 0
    consecutive_losses = 0
    session_day: str | None = None
    outcomes = baseline_outcomes or {}

    for dt, _, signal in parsed:
        day = dt.date().isoformat()
        if day != session_day:
            consecutive_losses = 0
            session_day = day
        reason = None
        if cooldown_remaining:
            cooldown_remaining -= 1
            reason = "post_loss_cooldown"
        elif allowed and not any(
            SESSION_WINDOWS_UTC[name.strip().lower()][0] <= dt.hour
            < SESSION_WINDOWS_UTC[name.strip().lower()][1]
            for name in allowed
        ):
            reason = "outside_allowed_session"
        elif require_close and signal.get("candle_closed_confirmed") is False:
            reason = "missing_candle_close_confirmation"
        elif preferred_styles and str(signal.get("setup_style") or "").strip().lower() not in {
            str(style).strip().lower() for style in preferred_styles
        }:
            reason = "outside_preferred_setup_styles"
        elif max_losses is not None and consecutive_losses >= max_losses:
            reason = "max_consecutive_losses_reached"

        if reason:
            skipped.append({**signal, "skip_reason": reason})
            continue
        filtered.append(signal)
        stamp = str(signal.get("timestamp") or signal.get("open_time"))
        outcome = outcomes.get(stamp)
        if outcome is not None:
            if outcome < 0:
                consecutive_losses += 1
                cooldown_remaining = cooldown
            elif outcome > 0:
                consecutive_losses = 0
    return filtered, skipped


def compare_raw_vs_guardrailed_backtest(
    candles: list[dict[str, Any]],
    raw_signals: list[dict[str, Any]],
    compiled_rule: dict[str, Any],
    backtest_runner: Callable[
        [list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]], dict[str, Any]
    ],
) -> dict[str, Any]:
    """Compare raw and guarded research reports using raw-run trade outcomes."""
    raw_report = backtest_runner(candles, raw_signals, compiled_rule)
    trades = raw_report.get("trades") or []
    outcomes: dict[str, float] = {}
    for trade in trades:
        stamp = trade.get("signal_timestamp")
        pnl = trade.get("net_pnl")
        if isinstance(stamp, str) and isinstance(pnl, (int, float)) and not isinstance(pnl, bool):
            outcomes[stamp] = float(pnl)
    guarded_signals, skipped = apply_behavioral_guardrails(
        raw_signals, compiled_rule, outcomes
    )
    guarded_report = backtest_runner(candles, guarded_signals, compiled_rule)
    raw_return = float(
        raw_report.get("net_return", raw_report.get("net_pnl", raw_report.get("total_r", 0.0)))
    )
    guarded_return = float(
        guarded_report.get(
            "net_return",
            guarded_report.get("net_pnl", guarded_report.get("total_r", 0.0)),
        )
    )
    return {
        "status": "research_only",
        "outcome_policy": "raw_baseline_trade_net_pnl",
        "raw_behavior": {"signal_count": len(raw_signals), "report": raw_report},
        "guardrailed_behavior": {
            "signal_count": len(guarded_signals),
            "skipped_count": len(skipped),
            "skipped_breakdown": _count_skip_reasons(skipped),
            "report": guarded_report,
        },
        "delta": {
            "win_rate_diff": round(
                float(guarded_report.get("win_rate", 0.0))
                - float(raw_report.get("win_rate", 0.0)),
                4,
            ),
            "net_return_diff": round(guarded_return - raw_return, 4),
            "trades_filtered_out": len(skipped),
        },
        "limitations": [
            (
                "Cooldown and loss-streak triggers use raw-baseline trade outcomes, "
                "not counterfactual guarded outcomes."
            ),
            (
                "The comparison is sensitive to the supplied fixed signals and "
                "does not establish future profitability."
            ),
            "UTC session windows are generic and must align with the instrument's market clock.",
        ],
        "live_execution_enabled": False,
        "paper_trading_enabled": False,
    }
