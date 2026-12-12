from collections.abc import Generator
from datetime import UTC, datetime

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.market_candle import MarketCandle
from trading_intelligence.database.session import get_db


def setup_database():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    return engine


def add_candle(session, *, broker, symbol, timestamp):
    session.add(
        MarketCandle(
            source="mt5",
            broker=broker,
            symbol=symbol,
            timeframe="M5",
            timestamp=timestamp,
            open=4200.0,
            high=4205.0,
            low=4198.0,
            close=4202.0,
            tick_volume=100,
            spread=15,
            real_volume=0,
            is_closed=True,
        )
    )


def test_gap_api_reports_persisted_missing_candles():
    engine = setup_database()
    try:
        with Session(engine) as session:
            add_candle(
                session,
                broker="Exness-Demo",
                symbol="XAUUSDm",
                timestamp=datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
            )
            add_candle(
                session,
                broker="Exness-Demo",
                symbol="XAUUSDm",
                timestamp=datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
            )
            session.commit()

        response = TestClient(app).get(
            "/api/v1/market-data/mt5/gaps/XAUUSDm",
            params={"timeframe": "M5", "calendar": "continuous"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["candles_checked"] == 2
        assert body["gap_count"] == 1
        assert body["gaps"][0]["missing_count"] == 1
        assert body["gaps"][0]["missing_timestamps"] == ["2026-12-08T10:05:00+00:00"]
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_gap_api_requires_calendar():
    engine = setup_database()
    try:
        response = TestClient(app).get("/api/v1/market-data/mt5/gaps/XAUUSDm")
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_gap_api_rejects_invalid_timeframe():
    engine = setup_database()
    try:
        response = TestClient(app).get(
            "/api/v1/market-data/mt5/gaps/XAUUSDm",
            params={"timeframe": "Q1", "calendar": "continuous"},
        )
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_gap_api_rejects_invalid_calendar():
    engine = setup_database()
    try:
        response = TestClient(app).get(
            "/api/v1/market-data/mt5/gaps/XAUUSDm",
            params={"calendar": "unknown"},
        )
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_gap_api_filters_by_broker_and_symbol():
    engine = setup_database()
    try:
        with Session(engine) as session:
            # Matching broker and symbol: one missing candle.
            for minute in (0, 10):
                add_candle(
                    session,
                    broker="Exness-Demo",
                    symbol="XAUUSDm",
                    timestamp=datetime(2026, 12, 8, 10, minute, tzinfo=UTC),
                )

            # Other broker: should not be included.
            add_candle(
                session,
                broker="Other-Demo",
                symbol="XAUUSDm",
                timestamp=datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
            )

            # Other symbol: should not be included.
            add_candle(
                session,
                broker="Exness-Demo",
                symbol="EURUSDm",
                timestamp=datetime(2026, 12, 8, 10, 0, tzinfo=UTC),
            )
            session.commit()

        response = TestClient(app).get(
            "/api/v1/market-data/mt5/gaps/XAUUSDm",
            params={
                "timeframe": "M5",
                "calendar": "continuous",
                "broker": "Exness-Demo",
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["candles_checked"] == 2
        assert body["gap_count"] == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_gap_api_returns_empty_result_without_candles():
    engine = setup_database()
    try:
        response = TestClient(app).get(
            "/api/v1/market-data/mt5/gaps/XAUUSDm",
            params={"calendar": "continuous"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["candles_checked"] == 0
        assert body["gap_count"] == 0
        assert body["gaps"] == []
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
