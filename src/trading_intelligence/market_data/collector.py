from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from trading_intelligence.market_data.mt5 import MetaTrader5Adapter
from trading_intelligence.market_data.repository import MarketCandleRepository
from trading_intelligence.market_data.tick_repository import MarketTickRepository


class MT5MarketDataCollector:
    """One supervised collection cycle; scheduling is deliberately external/opt-in."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        broker: str,
        symbols: list[str],
        timeframes: list[str],
        candle_count: int = 500,
        adapter_factory: Any = MetaTrader5Adapter,
    ) -> None:
        if not symbols or not timeframes:
            raise ValueError("At least one symbol and timeframe are required.")
        if not 1 <= candle_count <= 5000:
            raise ValueError("candle_count must be between 1 and 5000.")
        self.session_factory = session_factory
        self.broker = broker
        self.symbols = symbols
        self.timeframes = [item.upper() for item in timeframes]
        self.candle_count = candle_count
        self.adapter_factory = adapter_factory

    def run_once(self) -> dict[str, Any]:
        started_at = datetime.now(UTC)
        result: dict[str, Any] = {
            "broker": self.broker,
            "started_at": started_at.isoformat(),
            "finished_at": None,
            "status": "failed",
            "symbols_requested": self.symbols,
            "timeframes_requested": self.timeframes,
            "candles_received": 0,
            "candles_upserted": 0,
            "ticks_received": 0,
            "ticks_inserted": 0,
            "errors": [],
        }
        adapter = None
        try:
            adapter = self.adapter_factory()
            connection = adapter.connect()
            result["terminal"] = connection
            with self.session_factory() as session:
                repository = MarketCandleRepository(session, broker=self.broker)
                tick_repository = MarketTickRepository(session, broker=self.broker)
                for symbol in self.symbols:
                    if hasattr(adapter, "ticks"):
                        try:
                            ticks = adapter.ticks(symbol, lookback_seconds=120)
                            result["ticks_received"] += len(ticks)
                            result["ticks_inserted"] += tick_repository.upsert_many(ticks)
                        except Exception as exc:
                            session.rollback()
                            result["errors"].append(
                                {"symbol": symbol, "scope": "ticks", "error": str(exc)}
                            )
                    for timeframe in self.timeframes:
                        try:
                            candles = adapter.candles(
                                symbol,
                                timeframe,
                                self.candle_count,
                                include_current=False,
                            )
                            result["candles_received"] += len(candles)
                            result["candles_upserted"] += repository.upsert_many(candles)
                        except Exception as exc:
                            session.rollback()
                            result["errors"].append(
                                {
                                    "symbol": symbol,
                                    "timeframe": timeframe,
                                    "error": str(exc),
                                }
                            )
            if result["errors"]:
                result["status"] = (
                    "partial"\n                    if (result["candles_upserted"] or result["ticks_inserted"])\n                    else "failed"
                )
            else:
                result["status"] = "success"
        except Exception as exc:
            result["errors"].append({"scope": "connection", "error": str(exc)})
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception as exc:
                    result["errors"].append({"scope": "shutdown", "error": str(exc)})
            if result["errors"] and result["status"] == "success":
                result["status"] = (\n                    "partial"\n                    if (result["candles_upserted"] or result["ticks_inserted"])\n                    else "failed"\n                )
            result["finished_at"] = datetime.now(UTC).isoformat()
        self._record_run(result)
        return result

    def _record_run(self, result: dict[str, Any]) -> None:
        from trading_intelligence.database.models.market_data_run import MarketDataRun

        with self.session_factory() as session:
            session.add(
                MarketDataRun(
                    broker=self.broker,
                    status=result["status"],
                    started_at=datetime.fromisoformat(result["started_at"]),
                    finished_at=datetime.fromisoformat(result["finished_at"]),
                    candles_received=result["candles_received"],
                    candles_upserted=result["candles_upserted"],
                    error_count=len(result["errors"]),
                    details={
                        "errors": result["errors"],
                        "ticks_received": result["ticks_received"],
                        "ticks_inserted": result["ticks_inserted"],
                    },
                )
            )
            session.commit()
