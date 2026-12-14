"""Hinglish trade/no-trade reason extraction and dual loss post-mortem analysis."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Any

def _kw_regex(words: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(w) for w in words), re.I)


_ENTRY_PATTERNS = _kw_regex((
    "entry li", "entry le", "trade liya", "buy kiya", "sell kiya", "long kiya", "short kiya",
    "took a trade", "took the trade", "took entry", "entered because", "entering here", "trade active",
    "?????? ??", "????? ????", "??? ??", "??? ??", "?????? ???", "????? ??", "????? ??",
))
_NO_TRADE_PATTERNS = _kw_regex((
    "no trade", "skip", "avoid", "wait kar", "nahi liya", "nahi lunga", "not taking", "staying out",
    "choppy", "sideways", "sweep nahi", "confirmation nahi", "news hai", "max loss",
    "???? ????", "???? ????", "??????", "??? ??", "?????", "?????????? ????", "?????",
))
_LOSS_PATTERNS = _kw_regex((
    "sl hit", "stop loss", "loss hua", "loss ho gaya", "stopped out", "invalidated",
    "galat entry", "fomo", "tight sl", "spike me", "loss because", "lost because",
    "????? ???", "??? ???", "??? ??", "??? ??????",
))


@dataclass(frozen=True)
class TradeDecisionRecord:
    decision_type: str  # "trade_taken" | "trade_skipped" | "loss_review"
    trader_reason: str
    evidence_quote: str
    timestamp_sec: float
    confidence: float = 0.75
    symbol: str | None = None
    timeframe: str | None = None


@dataclass(frozen=True)
class DualLossPostMortem:
    trader_id: str
    symbol: str
    timeframe: str
    direction: str
    trader_stated_loss_reason: str
    agent_independent_causes: list[str]
    agreement_status: str  # "aligned" | "partial_overlap" | "blind_spot_detected"
    agent_blind_spot_note: str
    guardrail_recommendation: str
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_hinglish_trade_decisions(
    segments: Sequence[dict[str, Any]],
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> list[TradeDecisionRecord]:
    """Extract why the trader took, skipped, or lost a trade (English + Hinglish)."""
    records: list[TradeDecisionRecord] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        ts = float(seg.get("start_sec", seg.get("start", 0.0)) or 0.0)
        if _LOSS_PATTERNS.search(text):
            records.append(
                TradeDecisionRecord(
                    decision_type="loss_review",
                    trader_reason=text,
                    evidence_quote=text,
                    timestamp_sec=ts,
                    confidence=0.8,
                    symbol=symbol,
                    timeframe=timeframe,
                )
            )
        elif _NO_TRADE_PATTERNS.search(text):
            records.append(
                TradeDecisionRecord(
                    decision_type="trade_skipped",
                    trader_reason=text,
                    evidence_quote=text,
                    timestamp_sec=ts,
                    confidence=0.8,
                    symbol=symbol,
                    timeframe=timeframe,
                )
            )
        elif _ENTRY_PATTERNS.search(text):
            records.append(
                TradeDecisionRecord(
                    decision_type="trade_taken",
                    trader_reason=text,
                    evidence_quote=text,
                    timestamp_sec=ts,
                    confidence=0.75,
                    symbol=symbol,
                    timeframe=timeframe,
                )
            )
    return records


def _compute_atr(candles: Sequence[dict[str, Any]], period: int = 14) -> float:
    if len(candles) < 2:
        return 0.0
    trs: list[float] = []
    window = candles[-min(len(candles), period + 1):]
    for idx in range(1, len(window)):
        high = float(window[idx]["high"])
        low = float(window[idx]["low"])
        prev_close = float(window[idx - 1]["close"])
        trs.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    return sum(trs) / len(trs) if trs else 0.0


def analyze_loss_post_mortem(
    *,
    trader_id: str,
    symbol: str,
    timeframe: str,
    direction: str,
    entry_price: float,
    stop_loss: float,
    trader_stated_loss_reason: str,
    market_candles: Sequence[dict[str, Any]],
    revenge_risk: bool = False,
) -> DualLossPostMortem:
    """Independently diagnose why a trade lost using Exness OHLC candles vs trader explanation."""
    dir_norm = direction.strip().upper()
    causes: list[str] = []
    atr = _compute_atr(market_candles)
    sl_distance = abs(entry_price - stop_loss)

    if len(market_candles) >= 6:
        first_close = float(market_candles[0]["close"])
        last_close = float(market_candles[-1]["close"])
        trend_dir = "BUY" if last_close > first_close else "SELL"
        if dir_norm in {"BUY", "SELL"} and dir_norm != trend_dir:
            causes.append("counter_trend_against_recent_structure")

        recent_high = max(float(c["high"]) for c in market_candles[-5:])
        recent_low = min(float(c["low"]) for c in market_candles[-5:])
        net_move = abs(last_close - first_close)
        total_range = max(recent_high - recent_low, 1e-9)
        if atr > 0 and (net_move / total_range) < 0.25:
            causes.append("low_momentum_chop_session")

    if atr > 0 and isfinite(sl_distance) and sl_distance < (0.7 * atr):
        causes.append("tight_stop_loss_within_atr")

    if revenge_risk:
        causes.append("post_loss_revenge_or_overtrading_risk")

    if not causes:
        causes.append("normal_market_variance_or_execution_timing")

    stated_lower = trader_stated_loss_reason.lower()
    overlap = (
        ("tight" in stated_lower and "tight_stop_loss_within_atr" in causes)
        or ("trend" in stated_lower and "counter_trend_against_recent_structure" in causes)
        or ("chop" in stated_lower and "low_momentum_chop_session" in causes)
        or ("fomo" in stated_lower and "post_loss_revenge_or_overtrading_risk" in causes)
    )
    if overlap and len(causes) == 1:
        agreement = "aligned"
        note = "Trader diagnosis matches independent market-structure evidence."
    elif overlap:
        agreement = "partial_overlap"
        note = (
            "Trader identified part of the issue, "
            "but additional structural factors were present."
        )
    else:
        agreement = "blind_spot_detected"
        note = (
            f"Trader cited '{trader_stated_loss_reason}', whereas independent candle analysis "
            f"flagged: {', '.join(causes)}."
        )

    recommendation = (
        "Enforce SL >= 1.0x ATR and wait for directional BOS before entry."
        if (
            "tight_stop_loss_within_atr" in causes
            or "counter_trend_against_recent_structure" in causes
        )
        else "Skip low-momentum chop and apply post-loss cooldown."
    )
    return DualLossPostMortem(
        trader_id=trader_id,
        symbol=symbol,
        timeframe=timeframe,
        direction=dir_norm,
        trader_stated_loss_reason=trader_stated_loss_reason,
        agent_independent_causes=causes,
        agreement_status=agreement,
        agent_blind_spot_note=note,
        guardrail_recommendation=recommendation,
        metrics={
            "atr_14": round(atr, 5),
            "sl_distance": round(sl_distance, 5),
            "sl_to_atr_ratio": round(sl_distance / atr, 3) if atr > 0 else None,
            "candle_count": len(market_candles),
        },
    )


def save_post_mortem_report(
    decisions: Sequence[TradeDecisionRecord],
    post_mortems: Sequence[DualLossPostMortem],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "decision_counts": {
            "trade_taken": sum(1 for d in decisions if d.decision_type == "trade_taken"),
            "trade_skipped": sum(1 for d in decisions if d.decision_type == "trade_skipped"),
            "loss_review": sum(1 for d in decisions if d.decision_type == "loss_review"),
        },
        "decisions": [asdict(d) for d in decisions],
        "loss_post_mortems": [pm.to_dict() for pm in post_mortems],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
