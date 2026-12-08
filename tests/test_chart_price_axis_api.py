from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import chart_price_axis_routes
from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoEvent, VideoSource
from trading_intelligence.database.session import get_db
from trading_intelligence.video.storage import VideoStorage


def test_chart_price_axis_endpoint_persists_unverified_calibration(monkeypatch, tmp_path) -> None:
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
        chart_price_axis_routes, "VideoStorage", lambda: VideoStorage(root=tmp_path)
    )
    monkeypatch.setattr(
        chart_price_axis_routes,
        "analyze_chart_frame",
        lambda _path: {
            "engine": "tesseract",
            "word_count": 2,
            "mean_word_confidence": 0.95,
            "fields": {},
            "image_width": 800,
            "image_height": 500,
            "words": [
                {
                "text": "4300.0",
                "confidence": 0.95,
                "box": {"left": 740, "top": 90, "width": 45, "height": 12},
            },
                {
                "text": "4200.0",
                "confidence": 0.95,
                "box": {"left": 740, "top": 190, "width": 45, "height": 12},
            },
            ],
        },
    )
    monkeypatch.setattr(
        chart_price_axis_routes,
        "analyze_chart_structure",
        lambda _path: {
            "detector": "opencv_connected_wick_geometry_v3",
            "chart_region_candidate": {"bbox": {"x": 100, "y": 50, "width": 650, "height": 300}},
            "candle_geometry_candidates": [
                {
                    "color_class": "bullish_color_candidate",
                    "geometry_quality": "medium_heuristic",
                    "body": {"x": 200, "y": 120, "width": 8, "height": 20},
                    "upper_wick": {"y": 110},
                    "lower_wick": {"y": 140},
                }
            ],
        },
    )
    app.dependency_overrides[get_db] = override_get_db
    frame_dir = tmp_path / "processed" / "video_1" / "frames"
    frame_dir.mkdir(parents=True)
    (frame_dir / "frame_000003.jpg").write_bytes(b"test-frame")

    try:
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://axis.mp4")
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Axis calibration sample",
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

        client = TestClient(app)
        response = client.post(
            f"/api/v1/videos/{video_id}/calibrate-chart-price-axis/3"
        )
        assert response.status_code == 200
        body = response.json()
        assert body["timestamp_ms"] == 10000
        assert body["status"] == "calibrated_unverified"
        assert body["price_candidates"][0]["high_price_candidate"] == 4286.0
        assert body["rejected_geometry_candidate_count"] == 0
        assert (
            body["price_candidates"][0]["ohlc_status"]
            == "partial_high_low_only_open_close_unknown"
        )

        repeated = client.post(
            f"/api/v1/videos/{video_id}/calibrate-chart-price-axis/3"
        )
        assert repeated.status_code == 200

        with Session(engine) as session:
            events = session.query(VideoEvent).all()
            assert len(events) == 1
            assert events[0].event_type == "chart_price_axis_calibration"
            assert events[0].payload["detector"] == "ocr_price_axis_robust_linear_v1"
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_chart_price_axis_endpoint_rejects_missing_frame(monkeypatch, tmp_path) -> None:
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
        chart_price_axis_routes, "VideoStorage", lambda: VideoStorage(root=tmp_path)
    )
    app.dependency_overrides[get_db] = override_get_db
    try:
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://axis-missing.mp4")
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Missing axis frame",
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
            f"/api/v1/videos/{video_id}/calibrate-chart-price-axis/1"
        )
        assert response.status_code == 404
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
