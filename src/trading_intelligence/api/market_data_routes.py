from fastapi import APIRouter, HTTPException, Query

from trading_intelligence.market_data.mt5 import (
    MetaTrader5Adapter,
    MetaTrader5UnavailableError,
)

router = APIRouter(prefix="/api/v1/market-data/mt5", tags=["market-data"])


def _adapter() -> MetaTrader5Adapter:
    try:
        adapter = MetaTrader5Adapter()
        adapter.connect()
        return adapter
    except MetaTrader5UnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/status")
def mt5_status() -> dict[str, object]:
    adapter = MetaTrader5Adapter()
    try:
        return adapter.connect()
    except MetaTrader5UnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        adapter.close()


@router.get("/symbols")
def get_configured_symbols() -> dict[str, object]:
    adapter = _adapter()
    try:
        return {
            "broker_profile": "Exness demo (expected suffix m)",
            "symbols": adapter.configured_symbols(),
            "note": "Availability is read from the connected terminal; missing symbols are not inferred.",
        }
    finally:
        adapter.close()


@router.get("/{symbol}/candles")
def get_mt5_candles(
    symbol: str,
    timeframe: str = Query(default="M5", min_length=2, max_length=3),
    count: int = Query(default=500, ge=1, le=5000),
    include_current: bool = False,
) -> dict[str, object]:
    adapter = _adapter()
    try:
        candles = adapter.candles(
            symbol, timeframe, count, include_current=include_current
        )
        return {
            "symbol": symbol,
            "timeframe": timeframe.upper(),
            "count": len(candles),
            "source": "mt5",
            "candles": candles,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MetaTrader5UnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        adapter.close()


@router.get("/{symbol}/tick")
def get_mt5_tick(symbol: str) -> dict[str, object]:
    adapter = _adapter()
    try:
        return adapter.latest_tick(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MetaTrader5UnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        adapter.close()
