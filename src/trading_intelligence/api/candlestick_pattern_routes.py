from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from trading_intelligence.candlestick_patterns import detect_candlestick_patterns

router = APIRouter(prefix="/api/v1", tags=["candlestick-patterns"])


class PatternCandleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: str
    open: float
    high: float
    low: float
    close: float


class CandlestickPatternRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symbol: str | None = Field(default=None, max_length=32)
    timeframe: str | None = Field(default=None, max_length=16)
    candles: list[PatternCandleInput] = Field(min_length=1, max_length=10000)


@router.post("/candlestick-patterns/analyze")
def analyze_candlestick_patterns(request: CandlestickPatternRequest) -> dict[str, Any]:
    """Return rule-based OHLC pattern candidates; this endpoint does not create trade signals."""
    try:
        result = detect_candlestick_patterns(
            [candle.model_dump() for candle in request.candles]
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["symbol"] = request.symbol
    result["timeframe"] = request.timeframe
    return result
