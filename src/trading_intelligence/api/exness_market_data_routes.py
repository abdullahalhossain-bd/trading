"""Read-only Exness MT5 symbol discovery endpoints."""

from fastapi import APIRouter, HTTPException

from trading_intelligence.market_data.mt5 import (
    TIMEFRAMES,
    MetaTrader5Adapter,
    MetaTrader5UnavailableError,
)
from trading_intelligence.market_data.symbol_discovery import discover_symbols

router = APIRouter(prefix="/api/v1/market-data/mt5", tags=["market-data"])


@router.get("/symbols/search")
def search_exness_symbols(
    query: str,
    limit: int = 100,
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


@router.get("/verify")
def verify_exness_mt5_data(
    symbols: str = "XAUUSDm,BTCUSDm",
) -> dict[str, object]:
    """Verify Exness connection, exact requested symbols and history across MT5 timeframes."""
    requested = list(dict.fromkeys(part.strip() for part in symbols.split(",") if part.strip()))
    if not requested or len(requested) > 10:
        raise HTTPException(
            status_code=422,
            detail="Provide 1-10 comma-separated exact MT5 symbols.",
        )

    adapter = None
    try:
        adapter = MetaTrader5Adapter()
        connection = adapter.connect()
        broker = str(connection["broker"])
        if "exness" not in broker.casefold():
            raise HTTPException(
                status_code=409,
                detail=f"Connected MT5 server is not identified as Exness (server={broker}).",
            )

        results: list[dict[str, object]] = []
        for symbol in requested:
            info = adapter._mt5.symbol_info(symbol)
            if info is None:
                results.append({"symbol": symbol, "status": "symbol_not_found", "timeframes": []})
                continue
            timeframe_results: list[dict[str, object]] = []
            for timeframe in TIMEFRAMES:
                try:
                    candles = adapter.candles(symbol, timeframe, 3, include_current=False)
                    timeframe_results.append(
                        {
                            "timeframe": timeframe,
                            "status": "ok" if candles else "no_history",
                            "closed_candles": len(candles),
                            "latest_closed_candle_utc": (
                                candles[-1]["timestamp"] if candles else None
                            ),
                        }
                    )
                except (ValueError, MetaTrader5UnavailableError) as exc:
                    timeframe_results.append(
                        {"timeframe": timeframe, "status": "error", "error": str(exc)}
                    )
            successful = sum(item["status"] == "ok" for item in timeframe_results)
            results.append(
                {
                    "symbol": symbol,
                    "status": "ok" if successful else "no_history",
                    "contract": {
                        "description": str(getattr(info, "description", "") or ""),
                        "digits": int(getattr(info, "digits", 0) or 0),
                        "point": float(getattr(info, "point", 0.0) or 0.0),
                        "trade_contract_size": float(
                            getattr(info, "trade_contract_size", 0.0) or 0.0
                        ),
                        "visible": bool(getattr(info, "visible", False)),
                    },
                    "timeframes_verified": successful,
                    "timeframes_total": len(TIMEFRAMES),
                    "timeframes": timeframe_results,
                }
            )
        return {
            "broker": broker,
            "connected": True,
            "read_only": True,
            "timeframes_checked": list(TIMEFRAMES),
            "symbols": results,
        }
    except MetaTrader5UnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if adapter is not None:
            adapter.close()
