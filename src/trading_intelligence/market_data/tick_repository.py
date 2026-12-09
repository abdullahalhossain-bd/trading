from __future__ import annotations

import hashlib
import json
from datetime import datetime
from math import isfinite

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from trading_intelligence.database.models.market_tick import MarketTick


class MarketTickRepository:
    """Append-only, idempotent persistence for raw broker quote observations."""

    def __init__(self, session: Session, *, broker: str) -> None:
        self.session = session
        self.broker = broker

    def upsert_many(self, ticks: list[dict]) -> int:
        rows = [self._normalize(item) for item in ticks]
        if not rows:
            return 0
        dialect = self.session.get_bind().dialect.name
        inserted = 0
        for offset in range(0, len(rows), 500):
            batch = rows[offset : offset + 500]
            if dialect == "sqlite":
                statement = sqlite_insert(MarketTick).values(batch)
                statement = statement.on_conflict_do_nothing(
                    index_elements=["source", "broker", "symbol", "fingerprint"]
                )
            elif dialect == "postgresql":
                statement = pg_insert(MarketTick).values(batch)
                statement = statement.on_conflict_do_nothing(constraint="uq_market_tick_identity")
            else:
                for row in batch:
                    exists = (
                        self.session.query(MarketTick.id)
                        .filter_by(
                            source=row["source"],
                            broker=row["broker"],
                            symbol=row["symbol"],
                            fingerprint=row["fingerprint"],
                        )
                        .first()
                    )
                    if exists is None:
                        self.session.add(MarketTick(**row))
                        inserted += 1
                continue
            result = self.session.execute(statement)
            inserted += max(result.rowcount or 0, 0)
        self.session.commit()
        return inserted

    def _normalize(self, item: dict) -> dict:
        timestamp_ms = int(item["timestamp_ms"])
        prices = {key: float(item.get(key, 0)) for key in ("bid", "ask", "last")}
        volume = float(item.get("volume", 0))
        volume_real = float(item.get("volume_real", 0))
        if not all(isfinite(value) for value in (*prices.values(), volume, volume_real)):
            raise ValueError("Tick prices and volumes must be finite numbers.")
        if timestamp_ms <= 0 or volume < 0 or volume_real < 0:
            raise ValueError("Tick timestamp must be positive and volumes non-negative.")
        timestamp = item.get("timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        identity = {
            "timestamp_ms": timestamp_ms,
            "bid": prices["bid"],
            "ask": prices["ask"],
            "last": prices["last"],
            "volume": volume,
            "volume_real": volume_real,
            "flags": int(item.get("flags", 0)),
        }
        fingerprint = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return {
            "source": str(item.get("source", "mt5")),
            "broker": self.broker,
            "symbol": str(item["symbol"]),
            "timestamp_ms": timestamp_ms,
            "timestamp": timestamp,
            **prices,
            "volume": volume,
            "volume_real": volume_real,
            "flags": identity["flags"],
            "fingerprint": fingerprint,
        }
