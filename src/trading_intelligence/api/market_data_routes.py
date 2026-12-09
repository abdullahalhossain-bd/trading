from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.market_data_run import MarketDataRun
from trading_intelligence.database.session import get_db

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
                "ticks_received": run.ticks_received,
                "ticks_upserted": run.ticks_upserted,
                "gaps_detected": run.gaps_detected,
                "error_count": run.error_count,
                "details": run.details,
            }
            for run in runs
        ],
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
