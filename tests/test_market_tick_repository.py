from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.market_tick import MarketTick
from trading_intelligence.market_data.tick_repository import MarketTickRepository


@pytest.fixture
def session() -> Session:
    engine = create_engine("sqlite:///:memory:")
    MarketTick.__table__.create(engine)
    with Session(engine) as db:
        yield db


def _tick(timestamp_msc: int = 1796796000000, bid: float = 100.0) -> dict:
    return {
        "symbol": "XAUUSDm",
        "timestamp": datetime.fromtimestamp(timestamp_msc / 1000, tz=UTC).isoformat(),
        "timestamp_msc": timestamp_msc,
        "bid": bid,
        "ask": bid + 0.1,
        "last": bid + 0.05,
        "volume": 1.0,
        "source": "mt5",
    }


def test_tick_upsert_is_idempotent(session: Session) -> None:
    repository = MarketTickRepository(session, broker="Exness-Demo")

    assert repository.upsert_many([_tick()]) == 1
    assert repository.upsert_many([_tick(bid=100.2)]) == 1

    rows = session.scalars(select(MarketTick)).all()
    assert len(rows) == 1
    assert rows[0].bid == 100.2
    assert rows[0].broker == "Exness-Demo"


def test_tick_repository_rejects_crossed_quote(session: Session) -> None:
    tick = _tick()
    tick["ask"] = 99.0

    with pytest.raises(ValueError, match="bid cannot exceed ask"):
        MarketTickRepository(session, broker="Exness-Demo").upsert_many([tick])


def test_tick_repository_keeps_different_millisecond_samples(session: Session) -> None:
    repository = MarketTickRepository(session, broker="Exness-Demo")

    repository.upsert_many([_tick(), _tick(timestamp_msc=1796796001000)])

    assert len(session.scalars(select(MarketTick)).all()) == 2
