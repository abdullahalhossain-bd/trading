from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from trading_intelligence.database.models import DefinitionCandidate
from trading_intelligence.database.session import get_db
from trading_intelligence.market_structure import analyze_market_structure

router = APIRouter(prefix="/api/v1", tags=["market-structure"])


class CandleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: str
    open: float
    high: float
    low: float
    close: float


class MarketStructureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str | None = Field(default=None, max_length=32)
    timeframe: str | None = Field(default=None, max_length=16)
    candles: list[CandleInput] = Field(min_length=3, max_length=10000)
    left_bars: int = Field(default=2, ge=1, le=100)
    right_bars: int = Field(default=2, ge=1, le=100)
    equal_tolerance_price: float = Field(default=0.0, ge=0.0)
    min_fvg_gap_price: float = Field(default=0.0, ge=0.0)
    liquidity_sweep_buffer_price: float = Field(default=0.0, ge=0.0)
    displacement_atr_period: int = Field(default=14, ge=1, le=200)
    displacement_atr_multiplier: float = Field(default=1.5, gt=0.0)
    displacement_min_body_ratio: float = Field(default=0.65, gt=0.0, le=1.0)
    displacement_close_location_threshold: float = Field(default=0.75, ge=0.5, le=1.0)
    inducement_max_bars: int = Field(default=20, ge=1, le=500)
    definition_id: int | None = Field(default=None, ge=1)
    apply_approved_definition: bool = False


@router.post("/market-structure/analyze")
def analyze_market_structure_endpoint(
    request: MarketStructureRequest,
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    """Analyze OHLC candles; optionally shadow/apply a human-approved BOS definition."""
    parameters = {
        "left_bars": request.left_bars,
        "right_bars": request.right_bars,
        "equal_tolerance_price": request.equal_tolerance_price,
        "min_fvg_gap_price": request.min_fvg_gap_price,
        "liquidity_sweep_buffer_price": request.liquidity_sweep_buffer_price,
        "displacement_atr_period": request.displacement_atr_period,
        "displacement_atr_multiplier": request.displacement_atr_multiplier,
        "displacement_min_body_ratio": request.displacement_min_body_ratio,
        "displacement_close_location_threshold": request.displacement_close_location_threshold,
        "inducement_max_bars": request.inducement_max_bars,
    }
    candles = [item.model_dump() for item in request.candles]
    if request.apply_approved_definition and request.definition_id is None:
        raise HTTPException(
            status_code=422,
            detail="definition_id is required when apply_approved_definition is true.",
        )
    try:
        baseline = analyze_market_structure(candles, **parameters)
        result = baseline
        if request.definition_id is not None:
            candidate = session.get(DefinitionCandidate, request.definition_id)
            if candidate is None or candidate.status != "approved" or candidate.concept_key != "bos":
                raise HTTPException(
                    status_code=409,
                    detail="Only an approved BOS definition can be used by this detector.",
                )
            dimensions = candidate.dimensions or {}
            break_basis = dimensions.get("break_basis")
            if break_basis not in {"candle_close", "wick"}:
                raise HTTPException(
                    status_code=409,
                    detail="The approved definition has no unambiguous wick/close rule.",
                )
            allowed_timeframes = dimensions.get("timeframe")
            if (
                not request.timeframe
                or not isinstance(allowed_timeframes, list)
                or request.timeframe.upper() not in {str(item).upper() for item in allowed_timeframes}
            ):
                raise HTTPException(
                    status_code=409,
                    detail="The request timeframe does not match the approved definition.",
                )
            expected_trends = dimensions.get("trend_context") or []
            observed_bias = (baseline.get("summary") or {}).get("structure_bias")
            expects_bullish = any(
                str(item).casefold() in {"bullish", "uptrend"} for item in expected_trends
            )
            expects_bearish = any(
                str(item).casefold() in {"bearish", "downtrend"} for item in expected_trends
            )
            if expects_bullish and observed_bias != "bullish_structure":
                raise HTTPException(
                    status_code=409,
                    detail="Chart structure does not match the definition's bullish context.",
                )
            expects_range = any(
                str(item).casefold() in {"range", "ranging"} for item in expected_trends
            )
            expects_mixed = any(
                str(item).casefold() in {"mixed", "mixed_or_insufficient", "neutral"}
                for item in expected_trends
            )
            if expects_bearish and observed_bias != "bearish_structure":
                raise HTTPException(
                    status_code=409,
                    detail="Chart structure does not match the definition's bearish context.",
                )
            if expects_range and observed_bias != "mixed_or_insufficient_structure":
                raise HTTPException(
                    status_code=409,
                    detail="Chart structure does not match the definition's range context.",
                )
            if expects_mixed and observed_bias != "mixed_or_insufficient_structure":
                raise HTTPException(
                    status_code=409,
                    detail="Chart structure does not match the definition's mixed/neutral context.",
                )
            if candidate.exceptions:
                raise HTTPException(
                    status_code=409,
                    detail="This detector cannot safely enforce the definition's learned exceptions yet.",
                )
            candidate_result = analyze_market_structure(
                candles,
                bos_break_basis=break_basis,
                choch_break_basis="candle_close",
                **parameters,
            )
            expected_direction = dimensions.get("break_direction")
            expected_swing = str(dimensions.get("swing_reference", "")).casefold()
            expected_event_direction = {
                "upward": "bullish",
                "downward": "bearish",
            }.get(expected_direction)
            if expected_event_direction is None:
                raise HTTPException(
                    status_code=409,
                    detail="The approved definition has no supported break direction.",
                )
            if ("high" in expected_swing) != (expected_direction == "upward") or (
                "low" in expected_swing
            ) != (expected_direction == "downward"):
                raise HTTPException(
                    status_code=409,
                    detail="The approved swing reference conflicts with its break direction.",
                )
            mismatched_breaks = [
                item for item in candidate_result["structure_breaks"]
                if item["event_type"] == "BOS"
                and item["direction"] != expected_event_direction
            ]
            if mismatched_breaks:
                raise HTTPException(
                    status_code=409,
                    detail="Detected BOS direction does not match the approved definition.",
                )
            if request.apply_approved_definition:
                result = candidate_result
            result["definition_application"] = {
                "status": "applied" if request.apply_approved_definition else "shadow_only",
                "definition_id": candidate.id,
                "concept_key": candidate.concept_key,
                "version_number": candidate.version_number,
                "break_basis": break_basis,
                "timeframe": request.timeframe,
                "observed_structure_bias": observed_bias,
                "scope": "this_analysis_request_only",
                "human_approval_verified": True,
                "live_detector_default_unchanged": True,
            }
            if not request.apply_approved_definition:
                result["definition_shadow_comparison"] = {
                    "baseline_break_count": len(baseline["structure_breaks"]),
                    "candidate_break_count": len(candidate_result["structure_breaks"]),
                    "baseline_breaks": baseline["structure_breaks"],
                    "candidate_breaks": candidate_result["structure_breaks"],
                }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["symbol"] = request.symbol
    result["timeframe"] = request.timeframe
    return result
