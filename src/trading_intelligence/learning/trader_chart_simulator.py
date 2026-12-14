"""Simulate how a profiled trader would analyze any new chart + apply agent guardrails."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from trading_intelligence.learning.trade_post_mortem import _compute_atr
from trading_intelligence.learning.trader_behavior_profile import TraderBehaviorProfile
from trading_intelligence.learning.trader_behavioral_playbook import TraderBehavioralPlaybook


@dataclass(frozen=True)
class TraderChartAnalysis:
    trader_id: str
    symbol: str
    timeframe: str
    trader_would_take_trade: bool
    predicted_action: str  # "BUY" | "SELL" | "SKIP" | "WAIT_CONFIRMATION"
    trader_reasoning: list[str]
    agent_guardrail_verdict: str  # "ALLOW" | "CAUTION" | "BLOCK_BY_GUARDRAIL"
    agent_warnings: list[str]
    suggested_levels: dict[str, float | None] = field(default_factory=dict)
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_chart_as_trader(
    *,
    profile: TraderBehaviorProfile,
    symbol: str,
    timeframe: str,
    candles: Sequence[dict[str, Any]],
    playbook: TraderBehavioralPlaybook | None = None,
    session: str | None = None,
    detected_structures: Sequence[str] = (),
    past_loss_causes: Sequence[str] = (),
    consecutive_losses_today: int = 0,
) -> TraderChartAnalysis:
    """Analyze a new chart using the saved trader profile + independent agent guardrails."""
    if len(candles) < 5:
        return TraderChartAnalysis(
            trader_id=profile.trader_id,
            symbol=symbol,
            timeframe=timeframe,
            trader_would_take_trade=False,
            predicted_action="SKIP",
            trader_reasoning=["Insufficient closed candles for structural evaluation."],
            agent_guardrail_verdict="BLOCK_BY_GUARDRAIL",
            agent_warnings=["Minimum 5 closed candles required."],
            confidence=0.2,
        )

    atr = _compute_atr(candles)
    first_close = float(candles[0]["close"])
    last_close = float(candles[-1]["close"])
    recent_high = max(float(c["high"]) for c in candles[-5:])
    recent_low = min(float(c["low"]) for c in candles[-5:])
    total_range = max(recent_high - recent_low, 1e-9)
    is_chop = atr > 0 and (abs(last_close - first_close) / total_range) < 0.25
    bias = "BUY" if last_close > first_close else "SELL"

    trader_reasons: list[str] = []
    agent_warnings: list[str] = []
    skip_reasons: list[str] = []

    if session and profile.dominant_sessions and session.lower() not in {
        s.lower() for s in profile.dominant_sessions
    }:
        skip_reasons.append(
            f"Session '{session}' is outside trader's dominant sessions "
            f"{profile.dominant_sessions}."
        )

    no_trade_conds = {c.lower() for c in (playbook.no_trade_conditions if playbook else [])}
    if is_chop and any("chop" in c or "sideways" in c or "range" in c for c in no_trade_conds):
        skip_reasons.append("Market is choppy/sideways, matching trader's no-trade filter.")

    max_losses = playbook.max_losses_per_day if playbook else None
    if max_losses is not None and consecutive_losses_today >= max_losses:
        skip_reasons.append(f"Daily loss limit reached ({consecutive_losses_today}/{max_losses}).")

    cooldown = int((profile.risk_modifiers or {}).get("post_loss_cooldown_candles", 0) or 0)
    if cooldown > 0 and consecutive_losses_today > 0:
        agent_warnings.append(
            f"Post-loss cooldown active ({cooldown} candles) "
            "due to past revenge-trading cues."
        )

    if "tight_stop_loss_within_atr" in set(past_loss_causes):
        agent_warnings.append("Past post-mortems flagged tight SL losses; enforce SL >= 1.2x ATR.")
    if is_chop:
        agent_warnings.append("Independent candle check shows low-momentum chop.")

    styles = {s.lower() for s in profile.dominant_styles}
    structures_lower = {s.lower() for s in detected_structures}
    has_confirmation = bool(
        structures_lower & {"bos", "mss", "choch", "liquidity_sweep", "ob", "fvg"}
    )

    if skip_reasons:
        trader_reasons.extend(skip_reasons)
        action = "SKIP"
        would_trade = False
        conf = 0.78
    elif (
        ("smc" in styles or "ict" in styles or profile.recurring_rules)
        and not has_confirmation
        and detected_structures
    ):
        trader_reasons.append(
            "Trader style requires BOS/MSS/Liquidity confirmation before entry."
        )
        action = "WAIT_CONFIRMATION"
        would_trade = False
        conf = 0.68
    else:
        trader_reasons.append(
            f"Directional bias is {bias} aligned with trader styles "
            f"{profile.dominant_styles or ['price_action']}."
        )
        if has_confirmation:
            trader_reasons.append(f"Detected matching structures: {sorted(structures_lower)}.")
        action = bias
        would_trade = True
        conf = 0.76 if has_confirmation else 0.62

    if not would_trade and skip_reasons:
        verdict = "BLOCK_BY_GUARDRAIL"
    elif agent_warnings:
        verdict = "CAUTION"
    else:
        verdict = "ALLOW"

    sl_dist = max(atr * 1.2, total_range * 0.2)
    entry = round(last_close, 4)
    if action == "BUY":
        sl = round(entry - sl_dist, 4)
        tp = round(entry + sl_dist * 2.0, 4)
    elif action == "SELL":
        sl = round(entry + sl_dist, 4)
        tp = round(entry - sl_dist * 2.0, 4)
    else:
        sl = None
        tp = None

    return TraderChartAnalysis(
        trader_id=profile.trader_id,
        symbol=symbol,
        timeframe=timeframe,
        trader_would_take_trade=would_trade,
        predicted_action=action,
        trader_reasoning=trader_reasons,
        agent_guardrail_verdict=verdict,
        agent_warnings=agent_warnings,
        suggested_levels={
            "entry": entry,
            "stop_loss": sl,
            "take_profit": tp,
            "risk_reward": 2.0 if sl else None,
        },
        confidence=round(conf, 3),
    )
