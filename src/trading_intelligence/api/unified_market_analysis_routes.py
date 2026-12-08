from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from trading_intelligence.unified_market_analysis import analyze_unified_market

router = APIRouter(prefix="/api/v1", tags=["unified-market-analysis"])


class UnifiedCandleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: str
    open: float = Field(allow_inf_nan=False)
    high: float = Field(allow_inf_nan=False)
    low: float = Field(allow_inf_nan=False)
    close: float = Field(allow_inf_nan=False)


class UnifiedMarketAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str | None = Field(default=None, max_length=32)
    timeframe: str | None = Field(default=None, max_length=16)
    candles: list[UnifiedCandleInput] = Field(min_length=5, max_length=10000)
    left_bars: int = Field(default=2, ge=1, le=100)
    right_bars: int = Field(default=2, ge=1, le=100)
    equal_tolerance_price: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    min_fvg_gap_price: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    liquidity_sweep_buffer_price: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    displacement_atr_period: int = Field(default=14, ge=1, le=200)
    displacement_atr_multiplier: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    displacement_min_body_ratio: float = Field(
        default=0.65, gt=0.0, le=1.0, allow_inf_nan=False
    )
    displacement_close_location_threshold: float = Field(
        default=0.75, ge=0.5, le=1.0, allow_inf_nan=False
    )
    inducement_max_bars: int = Field(default=20, ge=1, le=500)


@router.post("/market-analysis/analyze")
def analyze_unified_market_endpoint(request: UnifiedMarketAnalysisRequest) -> dict[str, Any]:
    """Return unified OHLC evidence; this endpoint deliberately does not emit trade signals."""
    try:
        return analyze_unified_market(
            [candle.model_dump() for candle in request.candles],
            symbol=request.symbol,
            timeframe=request.timeframe,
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
