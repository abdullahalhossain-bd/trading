from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.session import get_db


def test_strategy_version_review_is_audited_and_has_one_way_transitions():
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
        trader = client.post(
            "/api/v1/traders", json={"display_name": "Review test trader"}
        ).json()
        strategy = client.post(
            "/api/v1/strategies",
            json={
                "trader_id": trader["id"],
                "name": "Reviewed setup",
                "market": "XAUUSD",
                "timeframe": "M5",
            },
        ).json()
        version = client.post(
            f"/api/v1/strategies/{strategy['id']}/versions",
            json={
                "version_number": 1,
                "version_kind": "original",
                "rules": {"conditions": ["sweep", "displacement", "BOS"]},
                "evidence_summary": {"source_id": "mt5-export-1"},
            },
        ).json()
        review_url = (
            f"/api/v1/strategies/{strategy['id']}/versions/{version['id']}/review"
        )
        approved = client.post(
            review_url,
            json={
                "decision": "approved",
                "reviewer": "human-reviewer",
                "rationale": "Cross-checked all evidence against broker candles.",
            },
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "approved"

        duplicate_approval = client.post(
            review_url,
            json={
                "decision": "approved",
                "reviewer": "human-reviewer",
                "rationale": "Attempt to approve the same version again.",
            },
        )
        assert duplicate_approval.status_code == 409

        revoked = client.post(
            review_url,
            json={
                "decision": "revoked",
                "reviewer": "human-reviewer",
                "rationale": "Later review found a source timestamp mismatch.",
            },
        )
        assert revoked.status_code == 200
        assert revoked.json()["status"] == "revoked"

        verification = client.get("/api/v1/audit-logs/verify")
        assert verification.status_code == 200
        assert verification.json()["valid"] is True
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
