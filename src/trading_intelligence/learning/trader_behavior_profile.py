"""Confidence- and frequency-weighted persistent trader behavior profiles."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable


@dataclass
class TraderBehaviorProfile:
    trader_id: str
    video_ids: list[str] = field(default_factory=list)
    cue_counts: dict[str, int] = field(default_factory=dict)
    cue_weights: dict[str, float] = field(default_factory=dict)
    session_counts: dict[str, int] = field(default_factory=dict)
    style_counts: dict[str, int] = field(default_factory=dict)
    dominant_sessions: list[str] = field(default_factory=list)
    dominant_styles: list[str] = field(default_factory=list)
    recurring_rules: list[dict[str, Any]] = field(default_factory=list)
    risk_modifiers: dict[str, Any] = field(default_factory=dict)
    updated_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TraderBehaviorProfile":
        allowed = cls.__dataclass_fields__
        return cls(**{key: item for key, item in value.items() if key in allowed})


def _confidence(item: Any) -> float:
    if not isinstance(item, dict):
        return 1.0
    try:
        value = float(item.get("confidence", 1.0))
    except (TypeError, ValueError):
        return 1.0
    return min(1.0, max(0.0, value))


def aggregate_trader_behavior_profile(
    trader_id: str,
    video_analyses: Iterable[dict[str, Any]],
    *,
    existing_profile: TraderBehaviorProfile | None = None,
    min_rule_occurrences: int = 2,
) -> TraderBehaviorProfile:
    """Merge unique video analyses; cue/rule evidence is weighted by confidence."""
    if not isinstance(trader_id, str) or not trader_id.strip():
        raise ValueError("trader_id must be a non-empty string.")
    if type(min_rule_occurrences) is not int or min_rule_occurrences < 1:
        raise ValueError("min_rule_occurrences must be a positive integer.")

    cue_counts = Counter(existing_profile.cue_counts if existing_profile else {})
    cue_weights = Counter(existing_profile.cue_weights if existing_profile else {})
    session_counts = Counter(existing_profile.session_counts if existing_profile else {})
    style_counts = Counter(existing_profile.style_counts if existing_profile else {})
    rule_stats: dict[str, dict[str, Any]] = {}
    if existing_profile:
        for item in existing_profile.recurring_rules:
            key = str(item.get("rule_key") or item.get("summary") or "").strip().lower()
            if key:
                rule_stats[key] = {
                    "rule": dict(item),
                    "occurrences": int(item.get("occurrences", 0)),
                    "confidence_weight": float(item.get("confidence_weight", item.get("occurrences", 0))),
                }
    seen = set(existing_profile.video_ids if existing_profile else [])

    for analysis in video_analyses:
        if not isinstance(analysis, dict):
            continue
        vid = str(analysis.get("video_id") or "").strip()
        if vid and vid in seen:
            continue
        if vid:
            seen.add(vid)
        segments = analysis.get("segments") or []
        if not isinstance(segments, list):
            continue
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            for cue in segment.get("behavior_cues") or []:
                key = str(cue.get("cue") if isinstance(cue, dict) else cue).strip().lower()
                if key:
                    cue_counts[key] += 1
                    cue_weights[key] += _confidence(cue)
            for rule in segment.get("trading_rules") or []:
                if isinstance(rule, dict):
                    key = str(rule.get("rule_key") or rule.get("summary") or "").strip().lower()
                    session = str(rule.get("session") or "").strip().lower()
                    style = str(rule.get("style") or "").strip().lower()
                else:
                    key, session, style = str(rule).strip().lower(), "", ""
                if not key:
                    continue
                confidence = _confidence(rule)
                entry = rule_stats.setdefault(key, {
                    "rule": dict(rule) if isinstance(rule, dict) else {"summary": key},
                    "occurrences": 0,
                    "confidence_weight": 0.0,
                })
                entry["occurrences"] += 1
                entry["confidence_weight"] += confidence
                if session:
                    session_counts[session] += 1
                if style:
                    style_counts[style] += 1

    recurring = []
    for key, stat in sorted(rule_stats.items(), key=lambda pair: (-pair[1]["confidence_weight"], pair[0])):
        if stat["occurrences"] >= min_rule_occurrences:
            recurring.append({
                **stat["rule"],
                "rule_key": key,
                "occurrences": stat["occurrences"],
                "confidence_weight": round(stat["confidence_weight"], 6),
                "mean_confidence": round(stat["confidence_weight"] / stat["occurrences"], 6),
            })

    revenge = cue_weights.get("revenge_trading", 0.0) + cue_weights.get("overtrading", 0.0)
    fomo = cue_weights.get("fomo", 0.0)
    patience = cue_weights.get("patience", 0.0) + cue_weights.get("wait_for_confirmation", 0.0)
    risk = {
        "post_loss_cooldown_candles": 3 if revenge >= 3.0 else 0,
        "max_consecutive_losses_per_session": 2 if revenge >= 3.0 else None,
        "require_candle_close_confirmation": fomo > patience,
        "fomo_score": round(fomo, 4),
        "patience_score": round(patience, 4),
        "revenge_score": round(revenge, 4),
        "evidence_basis": "confidence_weighted_behavior_cues",
    }
    return TraderBehaviorProfile(
        trader_id=trader_id.strip(),
        video_ids=sorted(seen),
        cue_counts=dict(cue_counts),
        cue_weights={key: round(value, 6) for key, value in cue_weights.items()},
        session_counts=dict(session_counts),
        style_counts=dict(style_counts),
        dominant_sessions=[key for key, _ in session_counts.most_common(2)],
        dominant_styles=[key for key, _ in style_counts.most_common(2)],
        recurring_rules=recurring,
        risk_modifiers=risk,
    )
