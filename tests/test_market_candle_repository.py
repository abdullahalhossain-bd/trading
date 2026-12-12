from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.market_candle import MarketCandle
from trading_intelligence.market_data.repository import MarketCandleRepository


@pytest.fixture
def session() -> Session:
    engine = create_engine("sqlite:///:memory:")
    MarketCandle.__table__.create(engine)
    with Session(engine) as db:
        yield db


def _candle(close: float = 2350.5) -> dict:
    return {
        "symbol": "XAUUSDm",
        "timeframe": "M5",
        "timestamp": datetime(2026, 12, 9, 6, 0, tzinfo=UTC).isoformat(),
        "open": 2350.0,
        "high": 2351.0,
        "low": 2349.0,
        "close": close,
        "tick_volume": 125,
        "spread": 20,
        "real_volume": 0,
        "is_closed": True,
        "source": "mt5",
    }


def test_upsert_is_idempotent_for_same_broker_symbol_interval(session: Session) -> None:
    repository = MarketCandleRepository(session, broker="Exness-Demo")

    assert repository.upsert_many([_candle()]) == 1
    assert repository.upsert_many([_candle(close=2350.75)]) == 1

    rows = session.scalars(select(MarketCandle)).all()
    assert len(rows) == 1
    assert rows[0].broker == "Exness-Demo"
    assert rows[0].symbol == "XAUUSDm"
    assert rows[0].close == 2350.75


def test_upsert_keeps_broker_accounts_separate(session: Session) -> None:
    MarketCandleRepository(session, broker="Exness-Demo").upsert_many([_candle()])
    MarketCandleRepository(session, broker="Exness-Real").upsert_many([_candle()])

    assert len(session.scalars(select(MarketCandle)).all()) == 2


def test_upsert_rejects_invalid_ohlc(session: Session) -> None:
    candle = _candle()
    candle["high"] = 2348.0

    with pytest.raises(ValueError, match="high is inconsistent"):
        MarketCandleRepository(session, broker="Exness-Demo").upsert_many([candle])
