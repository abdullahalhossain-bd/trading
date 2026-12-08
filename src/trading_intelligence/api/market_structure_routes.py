from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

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


@router.post("/market-structure/analyze")
def analyze_market_structure_endpoint(request: MarketStructureRequest) -> dict[str, Any]:
    """Analyze supplied OHLC candles and return confirmed swing/structure labels."""
    try:
        result = analyze_market_structure(
            [item.model_dump() for item in request.candles],
            left_bars=request.left_bars,
            right_bars=request.right_bars,
            equal_tolerance_price=request.equal_tolerance_price,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["symbol"] = request.symbol
    result["timeframe"] = request.timeframe
    return result
