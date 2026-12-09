import json
from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import routes as api_routes
from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoEvent, VideoSource
from trading_intelligence.database.session import get_db
from trading_intelligence.video.storage import VideoStorage


def test_video_timeline_merges_speech_and_visual_events(monkeypatch, tmp_path) -> None:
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
    app.dependency_overrides[get_db] = override_get_db
    transcript = {
        "language": "hi",
        "segments": [
            {"start_ms": 2500, "end_ms": 4200, "text": "Gold is bullish", "avg_logprob": -0.2},
            {"start_ms": 800, "end_ms": 1200, "text": "Wait for entry", "no_speech_prob": 0.01},
        ],
    }
    transcript_path = tmp_path / "processed" / "video_1" / "audio" / "transcript.json"
    transcript_path.parent.mkdir(parents=True)
    transcript_path.write_text(json.dumps(transcript), encoding="utf-8")

    try:
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://test.mp4")
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Gold trader",
                duration_ms=10000,
                language="hi",
                metadata_json={
                    "transcription": {
                        "status": "completed",
                        "transcript_path": "processed/video_1/audio/transcript.json",
                    },
                    "frame_extraction": {
                        "source_pts_mapping": {
                            "status": "completed",
                            "mapping_coverage": 1.0,
                        }
                    },
                },
            )
            session.add(video)
            session.flush()
            session.add(
                VideoEvent(
                    video_id=video.id,
                    event_type="scene_change_candidate",
                    timestamp_ms=2000,
                    description="Screen changed",
                    payload={"trading_interpretation": "unverified"},
                )
            )
            session.commit()
            video_id = video.id

        response = TestClient(app).get(f"/api/v1/videos/{video_id}/timeline")
        assert response.status_code == 200
        body = response.json()
        assert body["timeline_status"] == "ready"
        assert body["timeline_basis"] == "video_playback_time"
        assert body["frame_timestamp_mapping"]["mapping_coverage"] == 1.0
        assert body["item_count"] == 3
        assert [item["timestamp_ms"] for item in body["items"]] == [800, 2000, 2500]
        assert [item["source_kind"] for item in body["items"]] == [
            "speech",
            "visual",
            "speech",
        ]
        assert body["sources"]["speech"]["language"] == "hi"
        assert body["items"][1]["evidence_status"] == "unverified"
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_video_timeline_returns_visual_only_when_transcript_missing(monkeypatch, tmp_path) -> None:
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
    app.dependency_overrides[get_db] = override_get_db

    try:
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://test2.mp4")
            session.add(source)
            session.flush()
            video = Video(source_id=source.id, title="Visual only", metadata_json={})
            session.add(video)
            session.flush()
            session.add(
                VideoEvent(
                    video_id=video.id,
                    event_type="visual_change_candidate",
                    timestamp_ms=5000,
                    description="Chart changed",
                    payload={},
                )
            )
            session.commit()
            video_id = video.id

        response = TestClient(app).get(f"/api/v1/videos/{video_id}/timeline")
        assert response.status_code == 200
        body = response.json()
        assert body["timeline_status"] == "partial"
        assert body["sources"]["speech"]["status"] == "not_started"
        assert body["sources"]["visual"]["event_count"] == 1
        assert body["items"][0]["source_kind"] == "visual"
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
