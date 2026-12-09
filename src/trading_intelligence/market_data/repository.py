from datetime import datetime
from math import isfinite

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from trading_intelligence.database.models.market_candle import MarketCandle


class MarketCandleRepository:
    """Idempotent persistence for normalized candle batches."""

    def __init__(self, session: Session, *, broker: str) -> None:
        self.session = session
        self.broker = broker

    def upsert_many(self, candles: list[dict]) -> int:
        rows = [self._normalize(item) for item in candles]
        if not rows:
            return 0
        dialect = self.session.get_bind().dialect.name
        if dialect == "sqlite":
            statement = sqlite_insert(MarketCandle).values(rows)
        elif dialect == "postgresql":
            statement = pg_insert(MarketCandle).values(rows)
        else:
            return self._upsert_portable(rows)
        update_values = {
            key: getattr(statement.excluded, key)
            for key in (
                "open",
                "high",
                "low",
                "close",
                "tick_volume",
                "spread",
                "real_volume",
                "is_closed",
            )
        }
        if dialect == "postgresql":
            statement = statement.on_conflict_do_update(
                constraint="uq_market_candle_identity",
                set_=update_values,
            )
        else:
            statement = statement.on_conflict_do_update(
                index_elements=["source", "broker", "symbol", "timeframe", "timestamp"],
                set_=update_values,
            )
        self.session.execute(statement)
        self.session.commit()
        return len(rows)

    def _upsert_portable(self, rows: list[dict]) -> int:
        for row in rows:
            identity = {
                key: row[key]
                for key in ("source", "broker", "symbol", "timeframe", "timestamp")
            }
            existing = self.session.scalar(
                select(MarketCandle).filter_by(**identity)
            )
            if existing is None:
                self.session.add(MarketCandle(**row))
            else:
                for key, value in row.items():
                    if key not in identity:
                        setattr(existing, key, value)
        self.session.commit()
        return len(rows)

    def _normalize(self, item: dict) -> dict:
        timestamp = item["timestamp"]
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        prices = {key: float(item[key]) for key in ("open", "high", "low", "close")}
        if not all(isfinite(value) for value in prices.values()):
            raise ValueError("Candle prices must be finite numbers.")
        if prices["high"] < max(prices["open"], prices["close"], prices["low"]):
            raise ValueError("Candle high is inconsistent with OHLC values.")
        if prices["low"] > min(prices["open"], prices["close"], prices["high"]):
            raise ValueError("Candle low is inconsistent with OHLC values.")
        return {
            "source": str(item.get("source", "mt5")),
            "broker": self.broker,
            "symbol": str(item["symbol"]),
            "timeframe": str(item["timeframe"]).upper(),
            "timestamp": timestamp,
            **prices,
            "tick_volume": int(item.get("tick_volume", 0)),
            "spread": int(item.get("spread", 0)),
            "real_volume": int(item.get("real_volume", 0)),
            "is_closed": bool(item.get("is_closed", True)),
        }
