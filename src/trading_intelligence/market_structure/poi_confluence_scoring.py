"""Score SMC/ICT points of interest using explicit confluence evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

POIType = Literal["ORDER_BLOCK", "BREAKER_BLOCK", "MITIGATION_BLOCK", "FVG", "IFVG", "BPR"]
Direction = Literal["BUY", "SELL"]
Grade = Literal["A+", "A", "B", "C", "REJECT"]

WEIGHTS: dict[str, int] = {
    "unmitigated": 20,
    "htf_aligned": 15,
    "premium_discount": 15,
    "ote_zone": 10,
    "idm_swept": 15,
    "displacement_fvg": 10,
    "killzone": 10,
    "smt_confluence": 5,
}
"""Maximum contribution of each confluence; weights total exactly 100."""


@dataclass(frozen=True, slots=True)
class POICandidate:
    """A POI zone plus caller-supplied, independently established confluences."""

    poi_id: str
    poi_type: POIType
    direction: Direction
    zone_low: float
    zone_high: float
    is_unmitigated: bool = True
    htf_aligned: bool = False
    in_correct_premium_discount: bool = False
    in_ote_zone: bool = False
    idm_swept_before_poi: bool = False
    had_displacement_and_fvg: bool = False
    in_killzone: bool = False
    has_smt_confluence: bool = False


@dataclass(frozen=True, slots=True)
class ScoredPOI:
    """Score, grade, tradability gate, and auditable contribution breakdown."""

    poi_id: str
    poi_type: str
    direction: Direction
    zone_low: float
    zone_high: float
    score: int
    grade: Grade
    tradable: bool
    breakdown: dict[str, int] = field(default_factory=dict)
    missing_confluences: list[str] = field(default_factory=list)


def _validate_candidate(poi: POICandidate) -> tuple[float, float]:
    if not isinstance(poi, POICandidate):
        raise ValueError("poi must be a POICandidate")
    if not isinstance(poi.poi_id, str) or not poi.poi_id.strip():
        raise ValueError("poi_id must be a non-empty string")
    if poi.poi_type not in (
        "ORDER_BLOCK",
        "BREAKER_BLOCK",
        "MITIGATION_BLOCK",
        "FVG",
        "IFVG",
        "BPR",
    ):
        raise ValueError("poi_type is not supported")
    if poi.direction not in ("BUY", "SELL"):
        raise ValueError("direction must be BUY or SELL")

    prices: list[float] = []
    for name, value in (("zone_low", poi.zone_low), ("zone_high", poi.zone_high)):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite number")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not isfinite(number):
            raise ValueError(f"{name} must be finite")
        prices.append(number)
    low, high = prices
    if low > high:
        raise ValueError("zone_low must be less than or equal to zone_high")

    flag_names = (
        "is_unmitigated",
        "htf_aligned",
        "in_correct_premium_discount",
        "in_ote_zone",
        "idm_swept_before_poi",
        "had_displacement_and_fvg",
        "in_killzone",
        "has_smt_confluence",
    )
    if any(type(getattr(poi, name)) is not bool for name in flag_names):
        raise ValueError("all confluence flags must be booleans")
    return low, high


def score_poi(poi: POICandidate) -> ScoredPOI:
    """Compute a 0-100 score and grade for one POI.

    A mitigated POI is always rejected. A POI outside its correct
    premium/discount context is capped at grade C and is not tradable,
    regardless of its numerical confluence score.
    """
    low, high = _validate_candidate(poi)
    checks = {
        "unmitigated": poi.is_unmitigated,
        "htf_aligned": poi.htf_aligned,
        "premium_discount": poi.in_correct_premium_discount,
        "ote_zone": poi.in_ote_zone,
        "idm_swept": poi.idm_swept_before_poi,
        "displacement_fvg": poi.had_displacement_and_fvg,
        "killzone": poi.in_killzone,
        "smt_confluence": poi.has_smt_confluence,
    }
    breakdown = {name: WEIGHTS[name] if passed else 0 for name, passed in checks.items()}
    missing = [name for name, passed in checks.items() if not passed]
    total = sum(breakdown.values())

    if not poi.is_unmitigated:
        grade: Grade = "REJECT"
    elif not poi.in_correct_premium_discount:
        grade = "C"
    elif total >= 85:
        grade = "A+"
    elif total >= 70:
        grade = "A"
    elif total >= 55:
        grade = "B"
    else:
        grade = "C"

    return ScoredPOI(
        poi_id=poi.poi_id,
        poi_type=poi.poi_type,
        direction=poi.direction,
        zone_low=low,
        zone_high=high,
        score=total,
        grade=grade,
        tradable=grade in ("A+", "A", "B"),
        breakdown=breakdown,
        missing_confluences=missing,
    )


def rank_pois(
    candidates: list[POICandidate],
    *,
    min_score: int = 55,
    only_tradable: bool = False,
) -> list[ScoredPOI]:
    """Score and rank POIs from highest to lowest score.

    Equal scores retain their original input order. Filtering is applied after
    scoring, and `only_tradable` also enforces the score threshold.
    """
    if not isinstance(candidates, list):
        raise ValueError("candidates must be a list")
    if type(min_score) is not int or not 0 <= min_score <= 100:
        raise ValueError("min_score must be an integer between 0 and 100")
    if type(only_tradable) is not bool:
        raise ValueError("only_tradable must be a boolean")

    scored = [score_poi(candidate) for candidate in candidates]
    if only_tradable:
        scored = [item for item in scored if item.tradable and item.score >= min_score]
    else:
        scored = [item for item in scored if item.score >= min_score]
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored
