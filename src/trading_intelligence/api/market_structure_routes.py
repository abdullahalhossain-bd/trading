from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from trading_intelligence.market_structure import analyze_market_structure
from trading_intelligence.market_structure_mapping import build_market_structure_map
from trading_intelligence.market_structure_mss import detect_major_minor_mss
from trading_intelligence.market_structure_ibos import detect_internal_bos
from trading_intelligence.protected_levels import analyze_protected_levels
from trading_intelligence.inducement_detector import detect_inducement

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
    major_mss_left: int = Field(default=6, ge=1, le=100)
    major_mss_right: int = Field(default=6, ge=1, le=100)
    minor_mss_left: int = Field(default=2, ge=1, le=100)
    minor_mss_right: int = Field(default=2, ge=1, le=100)
    mss_min_displacement: float = Field(default=1.0, ge=0.0)
    mss_average_body_period: int = Field(default=14, ge=1, le=200)
    ibos_external_left: int = Field(default=8, ge=1, le=100)
    ibos_external_right: int = Field(default=8, ge=1, le=100)
    ibos_internal_left: int = Field(default=2, ge=1, le=100)
    ibos_internal_right: int = Field(default=2, ge=1, le=100)
    ibos_require_body_close: bool = True
    protected_left_bars: int = Field(default=3, ge=1, le=100)
    protected_right_bars: int = Field(default=3, ge=1, le=100)
    idm_swing_left: int = Field(default=3, ge=1, le=100)
    idm_swing_right: int = Field(default=3, ge=1, le=100)
    idm_internal_left: int = Field(default=1, ge=1, le=100)
    idm_internal_right: int = Field(default=1, ge=1, le=100)


@router.post("/market-structure/analyze")
def analyze_market_structure_endpoint(request: MarketStructureRequest) -> dict[str, Any]:
    """Analyze supplied OHLC candles and return confirmed swing/structure labels."""
    try:
        result = analyze_market_structure(
            [item.model_dump() for item in request.candles],
            left_bars=request.left_bars,
            right_bars=request.right_bars,
            equal_tolerance_price=request.equal_tolerance_price,
            min_fvg_gap_price=request.min_fvg_gap_price,
            liquidity_sweep_buffer_price=request.liquidity_sweep_buffer_price,
            displacement_atr_period=request.displacement_atr_period,
            displacement_atr_multiplier=request.displacement_atr_multiplier,
            displacement_min_body_ratio=request.displacement_min_body_ratio,
            displacement_close_location_threshold=request.displacement_close_location_threshold,
            inducement_max_bars=request.inducement_max_bars,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["market_structure_map"] = build_market_structure_map(
        [item.model_dump() for item in request.candles],
        result["pivots"],
        result["structure_breaks"],
    )
    result["market_structure_mss"] = detect_major_minor_mss(
        [item.model_dump() for item in request.candles],
        major_left=request.major_mss_left,
        major_right=request.major_mss_right,
        minor_left=request.minor_mss_left,
        minor_right=request.minor_mss_right,
        min_displacement=request.mss_min_displacement,
        average_body_period=request.mss_average_body_period,
    )
    result["internal_bos"] = detect_internal_bos(
        [item.model_dump() for item in request.candles],
        external_left=request.ibos_external_left,
        external_right=request.ibos_external_right,
        internal_left=request.ibos_internal_left,
        internal_right=request.ibos_internal_right,
        require_body_close=request.ibos_require_body_close,
    )
    result["protected_levels"] = analyze_protected_levels(
        [item.model_dump() for item in request.candles],
        left_bars=request.protected_left_bars,
        right_bars=request.protected_right_bars,
    )
    result["inducement"] = detect_inducement(
        [item.model_dump() for item in request.candles],
        swing_left=request.idm_swing_left,
        swing_right=request.idm_swing_right,
        internal_left=request.idm_internal_left,
        internal_right=request.idm_internal_right,
    )
    result["symbol"] = request.symbol
    result["timeframe"] = request.timeframe
    return result
