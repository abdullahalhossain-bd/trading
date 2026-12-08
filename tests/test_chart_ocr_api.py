from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import routes as api_routes
from trading_intelligence.api.main import app
from trading_intelligence.database import models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.session import get_db
from trading_intelligence.video.storage import VideoStorage


def test_chart_frame_ocr_endpoint_persists_unverified_observation(monkeypatch, tmp_path) -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(api_routes, "VideoStorage", lambda: VideoStorage(root=tmp_path))
    monkeypatch.setattr(
        api_routes,
        "analyze_chart_frame",
        lambda _path: {
            "frame": "frame_000002.jpg",
            "image_width": 1280,
            "image_height": 720,
            "engine": "tesseract",
            "raw_text": "GOLD M15 BUY 2345.60 SL 2338.00",
            "word_count": 6,
            "mean_word_confidence": 0.91,
            "words": [],
            "fields": {
                "symbols": ["XAUUSD"],
                "timeframes": ["M15"],
                "price_candidates": [2345.6, 2338.0],
                "trade_labels": {
                    "buy": True,
                    "sell": False,
                    "entry": False,
                    "stop_loss": True,
                    "take_profit": False,
                    "break_even": False,
                },
                "indicator_candidates": [],
            },
            "interpretation_status": "unverified_ocr_observation",
        },
    )
    app.dependency_overrides[get_db] = override_get_db
    frame_dir = tmp_path / "processed" / "video_1" / "frames"
    frame_dir.mkdir(parents=True)
    (frame_dir / "frame_000002.jpg").write_bytes(b"test-frame")

    try:
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://chart.mp4")
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Chart sample",
                metadata_json={
                    "frame_extraction": {
                        "status": "completed",
                        "fps": 0.2,
                        "output_dir": "processed/video_1/frames",
                    }
                },
            )
            session.add(video)
            session.commit()
            video_id = video.id

        response = TestClient(app).post(
            f"/api/v1/videos/{video_id}/analyze-chart-frame/2"
        )
        assert response.status_code == 200
        body = response.json()
        assert body["timestamp_ms"] == 5000
        assert body["evidence_status"] == "unverified"
        assert body["fields"]["symbols"] == ["XAUUSD"]

        with Session(engine) as session:
            from trading_intelligence.database.models.video import VideoEvent

            event = session.query(VideoEvent).one()
            assert event.event_type == "chart_ocr_observation"
            assert event.timestamp_ms == 5000
            assert event.payload["frame_index"] == 2
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
