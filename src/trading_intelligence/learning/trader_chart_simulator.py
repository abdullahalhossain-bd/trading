"""Simulate how a profiled trader would analyze any new chart + apply agent guardrails."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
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


def calibrate_trader_structure_style(
    *,
    trader_id: str,
    chunk_dir: str | Path,
    reconciliation_reports: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Calibrate how this trader marks MSS/i-BOS/Inducement vs default code."""
    import json
    from collections import Counter

    label_counts: Counter[str] = Counter()
    zone_counts: Counter[str] = Counter()
    tf_counts: Counter[str] = Counter()
    sym_counts: Counter[str] = Counter()
    tf_norm_map = {
        "1": "1m", "1m": "1m", "3": "3m", "3m": "3m", "5": "5m", "5m": "5m",
        "15": "15m", "15m": "15m", "30": "30m", "30m": "30m",
        "60": "1h", "1h": "1h", "240": "4h", "4h": "4h", "1d": "1d", "d": "1d",
    }
    for cp in sorted(Path(chunk_dir).glob("chunk_*.json")):
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for f in (data.get("frames") or []):
            if not isinstance(f, dict):
                continue
            meta = f.get("chart_metadata") if isinstance(f.get("chart_metadata"), dict) else {}
            raw_tf = str(
                meta.get("timeframe_normalized") or meta.get("timeframe_text")
                or f.get("timeframe_normalized") or f.get("timeframe_raw") or f.get("timeframe") or ""
            ).strip().lower()
            norm_tf = tf_norm_map.get(raw_tf)
            if norm_tf:
                tf_counts[norm_tf] += 1
            raw_sym = str(meta.get("symbol") or f.get("symbol") or "").strip().upper()
            if raw_sym and raw_sym not in {"UNKNOWN", "OTHER", "NONE"}:
                sym_counts[raw_sym] += 1
            for lbl in (f.get("structure_labels") or []):
                if isinstance(lbl, dict):
                    meaning = str(lbl.get("meaning") or "").strip()
                    raw_label = str(lbl.get("label") or "").strip()
                    name = raw_label if (not meaning or meaning.upper() in {"OTHER", "UNKNOWN"}) and raw_label else (meaning or raw_label)
                else:
                    name = str(lbl)
                if name and name.strip().upper() not in {"OTHER", "UNKNOWN"}:
                    label_counts[name.strip().upper()] += 1
            for z in (f.get("zones") or []):
                if isinstance(z, dict) and z.get("kind"):
                    zone_counts[str(z["kind"]).strip().lower()] += 1

    matched = 0
    total = 0
    mismatches: Counter[str] = Counter()
    for rep in reconciliation_reports:
        if not isinstance(rep, dict):
            continue
        total += 1
        if rep.get("matched") is True or rep.get("status") == "matched":
            matched += 1
        elif rep.get("mismatch_reason"):
            mismatches[str(rep["mismatch_reason"])] += 1

    preferred_concepts = [k for k, _ in label_counts.most_common(6)]
    dominant_timeframes = [k for k, _ in tf_counts.most_common(5)]
    dominant_symbols = [k for k, _ in sym_counts.most_common(5)]
    htf_candidates = [tf for tf in dominant_timeframes if tf in {"1h", "4h", "1d"}]
    return {
        "trader_id": trader_id,
        "preferred_concepts": preferred_concepts,
        "concept_counts": dict(label_counts),
        "zone_counts": dict(zone_counts),
        "timeframe_counts": dict(tf_counts),
        "dominant_timeframes": dominant_timeframes,
        "primary_execution_timeframe": dominant_timeframes[0] if dominant_timeframes else "1h",
        "htf_bias_timeframe": htf_candidates[0] if htf_candidates else None,
        "symbol_counts": dict(sym_counts),
        "dominant_symbols": dominant_symbols,
        "code_vs_trader_alignment_rate": round(matched / total, 4) if total else None,
        "deviation_patterns": dict(mismatches),
        "requires_inducement": any("INDUCEMENT" in c for c in preferred_concepts),
        "uses_internal_bos": any("BOS" in c for c in preferred_concepts),
    }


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
    structure_calibration: dict[str, Any] | None = None,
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
    raw_cal = [str(c).lower() for c in ((structure_calibration or {}).get("preferred_concepts") or [])]
    calibrated_concepts: set[str] = set()
    for c in raw_cal:
        if "mss" in c:
            calibrated_concepts.add("mss")
        elif "bos" in c:
            calibrated_concepts.add("bos")
        elif "inducement" in c:
            calibrated_concepts.add("inducement")
        elif "liquidity" in c or "sweep" in c or c in {"ts", "crt"}:
            calibrated_concepts.add("liquidity_sweep")
        elif "fvg" in c or "bpr" in c:
            calibrated_concepts.add("fvg")
        elif "ob" in c or "order block" in c:
            calibrated_concepts.add("ob")
    required_set = calibrated_concepts or {"bos", "mss", "choch", "liquidity_sweep", "ob", "fvg"}
    has_confirmation = bool(structures_lower & required_set)
    if (structure_calibration or {}).get("requires_inducement") and "inducement" not in structures_lower:
        agent_warnings.append("Trader calibration requires INDUCEMENT before entry, not yet detected on chart.")
    align_rate = (structure_calibration or {}).get("code_vs_trader_alignment_rate")
    if align_rate is not None and align_rate < 0.7:
        agent_warnings.append(
            f"Trader markings diverge from default code (alignment={align_rate:.0%}); apply trader overrides."
        )

    if skip_reasons:
        trader_reasons.extend(skip_reasons)
        action = "SKIP"
        would_trade = False
        conf = 0.78
    elif (
        (calibrated_concepts and not has_confirmation)
        or (
            ("smc" in styles or "ict" in styles or profile.recurring_rules)
            and not has_confirmation
            and detected_structures
        )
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
