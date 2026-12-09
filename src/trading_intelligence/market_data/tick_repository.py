from datetime import datetime
from math import isfinite

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from trading_intelligence.database.models.market_tick import MarketTick


class MarketTickRepository:
    """Idempotent storage for sampled broker quote ticks."""

    def __init__(self, session: Session, *, broker: str) -> None:
        self.session = session
        self.broker = broker

    def upsert_many(self, ticks: list[dict]) -> int:
        rows = [self._normalize(item) for item in ticks]
        if not rows:
            return 0
        dialect = self.session.get_bind().dialect.name
        if dialect == "sqlite":
            statement = sqlite_insert(MarketTick).values(rows)
        elif dialect == "postgresql":
            statement = pg_insert(MarketTick).values(rows)
        else:
            return self._upsert_portable(rows)
        updates = {
            key: getattr(statement.excluded, key)
            for key in ("bid", "ask", "last", "volume", "timestamp")
        }
        if dialect == "postgresql":
            statement = statement.on_conflict_do_update(
                constraint="uq_market_tick_identity", set_=updates
            )
        else:
            statement = statement.on_conflict_do_update(
                index_elements=["broker", "symbol", "timestamp_msc"],
                set_=updates,
            )
        self.session.execute(statement)
        self.session.commit()
        return len(rows)

    def _upsert_portable(self, rows: list[dict]) -> int:
        for row in rows:
            existing = self.session.scalar(
                select(MarketTick).filter_by(
                    broker=row["broker"],
                    symbol=row["symbol"],
                    timestamp_msc=row["timestamp_msc"],
                )
            )
            if existing is None:
                self.session.add(MarketTick(**row))
            else:
                for key in ("source", "timestamp", "bid", "ask", "last", "volume"):
                    setattr(existing, key, row[key])
        self.session.commit()
        return len(rows)

    def _normalize(self, item: dict) -> dict:
        timestamp = item["timestamp"]
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        timestamp_msc = int(item.get("timestamp_msc") or round(timestamp.timestamp() * 1000))
        prices = {key: float(item[key]) for key in ("bid", "ask", "last")}
        volume = float(item.get("volume", 0.0))
        if not all(isfinite(value) for value in (*prices.values(), volume)):
            raise ValueError("Tick prices and volume must be finite numbers.")
        if prices["bid"] < 0 or prices["ask"] < 0 or volume < 0:
            raise ValueError("Tick prices and volume cannot be negative.")
        if prices["ask"] and prices["bid"] > prices["ask"]:
            raise ValueError("Tick bid cannot exceed ask.")
        return {
            "source": str(item.get("source", "mt5")),
            "broker": self.broker,
            "symbol": str(item["symbol"]),
            "timestamp": timestamp,
            "timestamp_msc": timestamp_msc,
            **prices,
            "volume": volume,
        }
