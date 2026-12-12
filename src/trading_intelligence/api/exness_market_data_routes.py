"""Read-only Exness MT5 symbol discovery endpoints."""

from fastapi import APIRouter, HTTPException, Query

from trading_intelligence.market_data.mt5 import (
    TIMEFRAMES,
    MetaTrader5Adapter,
    MetaTrader5UnavailableError,
)
from trading_intelligence.market_data.symbol_discovery import discover_symbols

router = APIRouter(prefix="/api/v1/market-data/mt5", tags=["market-data"])


@router.get("/symbols/search")
def search_exness_symbols(
    query: str = Query(min_length=1, max_length=32),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, object]:
    """Return exact symbol names exposed by the connected Exness terminal."""
    adapter = None
    try:
        adapter = MetaTrader5Adapter()
        connection = adapter.connect()
        broker = str(connection["broker"])
        if "exness" not in broker.casefold():
            raise HTTPException(
                status_code=409,
                detail=(
                    "Connected MT5 server is not identified as Exness; "
                    f"refusing Exness symbol discovery (server={broker})."
                ),
            )
        symbols = discover_symbols(adapter._mt5, query, limit=limit)
        return {
            "broker": broker,
            "query": query.strip().upper(),
            "count": len(symbols),
            "symbols": symbols,
            "supported_timeframes": list(TIMEFRAMES),
            "read_only": True,
            "note": "Use the exact returned symbol name; do not infer broker suffixes.",
        }
    except MetaTrader5UnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if adapter is not None:
            adapter.close()


@router.get("/timeframes")
def get_supported_mt5_timeframes() -> dict[str, object]:
    """List MT5 timeframe keys supported by the installed adapter."""
    return {"timeframes": list(TIMEFRAMES), "default_selection": None}
