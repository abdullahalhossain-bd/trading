from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from trading_intelligence.database.models.market_tick import MarketTick
from trading_intelligence.market_data.tick_repository import MarketTickRepository


@pytest.fixture
def session_factory() -> sessionmaker[Session]:
    engine = create_engine("sqlite:///:memory:")
    MarketTick.__table__.create(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def tick(**overrides):
    item = {
        "symbol": "XAUUSDm",
        "timestamp_ms": 1796803200123,
        "timestamp": datetime.fromtimestamp(1796803200.123, tz=UTC).isoformat(),
        "bid": 4201.0,
        "ask": 4201.2,
        "last": 4201.1,
        "volume": 2.0,
        "volume_real": 0.0,
        "flags": 6,
        "source": "mt5",
    }
    item.update(overrides)
    return item


def test_tick_repository_persists_and_deduplicates(session_factory):
    with session_factory() as session:
        repository = MarketTickRepository(session, broker="Exness-Demo")
        assert repository.upsert_many([tick(), tick()]) == 2
        assert repository.upsert_many([tick()]) == 1
        rows = session.scalars(select(MarketTick)).all()
        assert len(rows) == 1
        assert rows[0].broker == "Exness-Demo"
        assert rows[0].timestamp_ms == 1796803200123
        assert rows[0].bid == 4201.0


def test_tick_repository_keeps_distinct_same_millisecond_observations(session_factory):
    with session_factory() as session:
        repository = MarketTickRepository(session, broker="Exness-Demo")
        repository.upsert_many([tick(), tick(bid=4201.1)])
        assert len(session.scalars(select(MarketTick)).all()) == 2


def test_tick_repository_rejects_non_finite_prices(session_factory):
    with session_factory() as session:
        repository = MarketTickRepository(session, broker="Exness-Demo")
        with pytest.raises(ValueError, match="finite"):
            repository.upsert_many([tick(bid=float("nan"))])
