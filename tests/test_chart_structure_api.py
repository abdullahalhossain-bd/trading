from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import chart_structure_routes
from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoEvent, VideoSource
from trading_intelligence.database.session import get_db
from trading_intelligence.video.storage import VideoStorage


def test_chart_structure_endpoint_persists_unverified_pixel_candidates(
    monkeypatch, tmp_path
) -> None:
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
        chart_structure_routes, "VideoStorage", lambda: VideoStorage(root=tmp_path)
    )
    monkeypatch.setattr(
        chart_structure_routes,
        "analyze_chart_structure",
        lambda _path: {
            "frame": "frame_000003.jpg",
            "image_width": 1280,
            "image_height": 720,
            "detector": "opencv_color_components_hough_v2",
            "candle_component_candidates": [
                {
                    "color_class": "bullish_color_candidate",
                    "bbox": {"x": 100, "y": 80, "width": 8, "height": 40},
                }
            ],
            "line_candidates": [
                {
                    "kind": "horizontal_line_candidate",
                    "start": {"x": 10, "y": 300},
                    "end": {"x": 900, "y": 300},
                    "length_px": 890.0,
                    "angle_degrees": 0.0,
                }
            ],
            "counts": {
                "color_components": 1,
                "bullish_color_components": 1,
                "bearish_color_components": 0,
                "horizontal_lines": 1,
                "diagonal_lines": 0,
            },
            "interpretation_status": "unverified_pixel_geometry",
            "limitations": ["Pixel coordinates are not market prices."],
        },
    )
    app.dependency_overrides[get_db] = override_get_db
    frame_dir = tmp_path / "processed" / "video_1" / "frames"
    frame_dir.mkdir(parents=True)
    (frame_dir / "frame_000003.jpg").write_bytes(b"test-frame")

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

        client = TestClient(app)
        response = client.post(
            f"/api/v1/videos/{video_id}/detect-chart-structure/3"
        )
        assert response.status_code == 200
        body = response.json()
        assert body["timestamp_ms"] == 10000
        assert body["evidence_status"] == "unverified"
        assert body["counts"]["bullish_color_components"] == 1

        repeated = client.post(
            f"/api/v1/videos/{video_id}/detect-chart-structure/3"
        )
        assert repeated.status_code == 200

        with Session(engine) as session:
            events = session.query(VideoEvent).all()
            assert len(events) == 1
            assert events[0].event_type == "chart_structure_observation"
            assert events[0].timestamp_ms == 10000
            assert events[0].payload["frame_index"] == 3
            assert events[0].payload["detector"] == "opencv_color_components_hough_v2"
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_chart_structure_endpoint_rejects_missing_frame(monkeypatch, tmp_path) -> None:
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
        chart_structure_routes, "VideoStorage", lambda: VideoStorage(root=tmp_path)
    )
    app.dependency_overrides[get_db] = override_get_db

    try:
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://missing.mp4")
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Missing frame",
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
            f"/api/v1/videos/{video_id}/detect-chart-structure/1"
        )
        assert response.status_code == 404
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
