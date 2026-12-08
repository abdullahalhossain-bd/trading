from collections.abc import Generator
from hashlib import sha256

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import routes as api_routes
from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.audit_log import AuditLog
from trading_intelligence.database.models.video import Video
from trading_intelligence.database.session import get_db
from trading_intelligence.video.storage import VideoStorage


def test_video_upload_api_persists_file_and_checksum(monkeypatch, tmp_path) -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(
        api_routes,
        "VideoStorage",
        lambda: VideoStorage(root=tmp_path, max_size_bytes=1024),
    )
    app.dependency_overrides[get_db] = override_get_db
    payload = b"sample mp4 bytes"

    try:
        client = TestClient(app)
        response = client.post(
            "/api/v1/videos/upload",
            files={"file": ("gold-session.mp4", payload, "video/mp4")},
        )

        assert response.status_code == 201
        body = response.json()
        assert body["sha256"] == sha256(payload).hexdigest()
        assert body["status"] == "stored"

        with Session(engine) as session:
            video = session.get(Video, body["id"])
            assert video is not None
            stored_path = tmp_path / video.storage_uri.removeprefix("local-video://")
            assert stored_path.read_bytes() == payload
            audit_rows = list(session.scalars(select(AuditLog)).all())
            assert len(audit_rows) == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
