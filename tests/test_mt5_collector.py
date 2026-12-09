from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from trading_intelligence.database.models.market_candle import MarketCandle
from trading_intelligence.database.models.market_data_run import MarketDataRun
from trading_intelligence.market_data.collector import MT5MarketDataCollector


class FakeAdapter:
    def __init__(self, *, fail_symbol: str | None = None) -> None:
        self.fail_symbol = fail_symbol
        self.closed = False

    def connect(self) -> dict:
        return {"connected": True, "data_source": "fake"}

    def candles(self, symbol: str, timeframe: str, count: int, *, include_current: bool):
        assert include_current is False
        if symbol == self.fail_symbol:
            raise RuntimeError("symbol unavailable")
        return [
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": datetime(2026, 12, 9, 6, 0, tzinfo=UTC).isoformat(),
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "close": 101.0,
                "tick_volume": 10,
                "spread": 2,
                "real_volume": 0,
                "is_closed": True,
                "source": "mt5",
            }
        ]

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def session_factory() -> sessionmaker[Session]:
    engine = create_engine("sqlite:///:memory:")
    MarketCandle.__table__.create(engine)
    MarketDataRun.__table__.create(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_collector_persists_closed_candles_and_run_health(
    session_factory: sessionmaker[Session],
) -> None:
    adapter = FakeAdapter()
    collector = MT5MarketDataCollector(
        session_factory,
        broker="Exness-Demo",
        symbols=["XAUUSDm"],
        timeframes=["M5"],
        adapter_factory=lambda: adapter,
    )

    result = collector.run_once()

    assert result["status"] == "success"
    assert result["candles_received"] == 1
    assert result["candles_upserted"] == 1
    assert adapter.closed is True
    with session_factory() as session:
        assert len(session.scalars(select(MarketCandle)).all()) == 1
        run = session.scalar(select(MarketDataRun))
        assert run is not None
        assert run.status == "success"
        assert run.candles_upserted == 1


def test_collector_records_partial_failure_and_continues_other_symbols(
    session_factory: sessionmaker[Session],
) -> None:
    adapter = FakeAdapter(fail_symbol="BTCUSDm")
    collector = MT5MarketDataCollector(
        session_factory,
        broker="Exness-Demo",
        symbols=["XAUUSDm", "BTCUSDm"],
        timeframes=["M5"],
        adapter_factory=lambda: adapter,
    )

    result = collector.run_once()

    assert result["status"] == "partial"
    assert result["candles_upserted"] == 1
    assert len(result["errors"]) == 1
    assert adapter.closed is True
