from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.market_candle import MarketCandle
from trading_intelligence.database.models.market_data_run import MarketDataRun
from trading_intelligence.database.session import get_db
from trading_intelligence.market_data.gaps import find_candle_gaps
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
            "note": (
                "Availability is read from the connected terminal; "
                "missing symbols are not inferred."
            ),
        }
    finally:
        adapter.close()


@router.get("/runs")
def get_collector_runs(
    limit: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_db),
) -> dict[str, object]:
    runs = session.scalars(
        select(MarketDataRun).order_by(MarketDataRun.started_at.desc()).limit(limit)
    ).all()
    return {
        "count": len(runs),
        "runs": [
            {
                "id": run.id,
                "broker": run.broker,
                "status": run.status,
                "started_at": run.started_at.isoformat(),
                "finished_at": run.finished_at.isoformat(),
                "candles_received": run.candles_received,
                "candles_upserted": run.candles_upserted,
                "error_count": run.error_count,
                "details": run.details,
            }
            for run in runs
        ],
    }


@router.get("/gaps/{symbol}")
def get_persisted_candle_gaps(
    symbol: str,
    timeframe: str = Query(default="M5", min_length=2, max_length=3),
    calendar: Literal["continuous", "weekdays", "exness_xauusd"] = Query(...),
    broker: str = Query(default="Exness-Demo", min_length=1, max_length=64),
    limit: int = Query(default=5000, ge=2, le=20000),
    session: Session = Depends(get_db),
) -> dict[str, object]:
    """Report missing expected bar opens; never synthesize replacement candles."""
    timeframe = timeframe.upper()
    rows = session.scalars(
        select(MarketCandle)
        .where(
            MarketCandle.broker == broker,
            MarketCandle.symbol == symbol,
            MarketCandle.timeframe == timeframe,
            MarketCandle.is_closed.is_(True),
        )
        .order_by(MarketCandle.timestamp.desc())
        .limit(limit)
    ).all()
    candles = [{"timestamp": row.timestamp} for row in reversed(rows)]
    try:
        gaps = find_candle_gaps(candles, timeframe=timeframe, calendar=calendar)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "broker": broker,
        "symbol": symbol,
        "timeframe": timeframe,
        "calendar": calendar,
        "candles_checked": len(candles),
        "gap_count": len(gaps),
        "gaps": gaps,
        "note": (
            "Calendar is an explicit approximation. Exness XAUUSD session hours are "
            "based on the symbol specification and may change for holidays or "
            "daylight-saving/session updates; verify the current broker schedule."
        ),
    }


@router.get("/{symbol}/candles")
def get_mt5_candles(
    symbol: str,
    timeframe: str = Query(default="M5", min_length=2, max_length=3),
    count: int = Query(default=500, ge=1, le=5000),
    include_current: bool = False,
) -> dict[str, object]:
    adapter = _adapter()
    try:
        candles = adapter.candles(symbol, timeframe, count, include_current=include_current)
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
