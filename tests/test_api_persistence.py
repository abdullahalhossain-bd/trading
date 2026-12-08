from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.main import app
from trading_intelligence.database import models
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.audit_log import AuditLog
from trading_intelligence.database.session import get_db


def test_data_api_persists_records_and_appends_audit_chain() -> None:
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
    try:
        client = TestClient(app)

        trader_response = client.post(
            "/api/v1/traders",
            json={"display_name": "Gold Trader", "status": "candidate"},
        )
        assert trader_response.status_code == 201
        trader_id = trader_response.json()["id"]

        source_response = client.post(
            "/api/v1/video-sources",
            json={
                "source_type": "upload",
                "source_uri": "file:///test/gold-session.mp4",
                "title": "Gold session",
                "metadata": {"origin": "test"},
            },
        )
        assert source_response.status_code == 201
        source_id = source_response.json()["id"]

        video_response = client.post(
            "/api/v1/videos",
            json={
                "source_id": source_id,
                "trader_id": trader_id,
                "title": "Gold session",
                "duration_ms": 60000,
            },
        )
        assert video_response.status_code == 201
        video_id = video_response.json()["id"]

        event_response = client.post(
            "/api/v1/video-events",
            json={
                "video_id": video_id,
                "event_type": "possible_entry",
                "timestamp_ms": 12000,
                "description": "Potential entry observation",
                "confidence": 0.72,
            },
        )
        assert event_response.status_code == 201
        event_id = event_response.json()["id"]

        evidence_response = client.post(
            "/api/v1/evidence",
            json={
                "video_id": video_id,
                "video_event_id": event_id,
                "evidence_type": "chart_observation",
                "source_timestamp_ms": 12000,
                "content_text": "Potential bullish structure",
                "confidence": 0.72,
            },
        )
        assert evidence_response.status_code == 201
        assert evidence_response.json()["verification_status"] == "unverified"

        strategy_response = client.post(
            "/api/v1/strategies",
            json={
                "trader_id": trader_id,
                "name": "Original Gold Strategy",
                "market": "XAUUSD",
                "timeframe": "M5",
            },
        )
        assert strategy_response.status_code == 201
        strategy_id = strategy_response.json()["id"]

        version_response = client.post(
            f"/api/v1/strategies/{strategy_id}/versions",
            json={
                "version_number": 1,
                "version_kind": "original",
                "rules": {"entry_conditions": []},
            },
        )
        assert version_response.status_code == 201

        verification = client.get("/api/v1/audit-logs/verify")
        assert verification.status_code == 200
        assert verification.json() == {
            "valid": True,
            "records_checked": 7,
            "first_invalid_id": None,
        }

        with Session(engine) as session:
            audit_rows = list(
                session.scalars(select(AuditLog).order_by(AuditLog.id)).all()
            )
            assert len(audit_rows) == 7
            assert audit_rows[0].previous_hash is None
            for previous, current in zip(audit_rows, audit_rows[1:], strict=False):
                assert current.previous_hash == previous.record_hash
                assert current.record_hash

            assert session.get(models.Trader, trader_id) is not None
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
