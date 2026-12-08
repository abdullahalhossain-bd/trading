import json
from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import transcript_analysis_routes
from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoEvent, VideoSource
from trading_intelligence.database.session import get_db
from trading_intelligence.video.storage import VideoStorage


def test_trade_evidence_timeline_links_only_nearby_visual_events(monkeypatch, tmp_path):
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
        transcript_analysis_routes,
        "VideoStorage",
        lambda: VideoStorage(root=tmp_path),
    )
    app.dependency_overrides[get_db] = override_get_db
    analysis_path = tmp_path / "processed" / "video_1" / "transcript_analysis.json"
    analysis_path.parent.mkdir(parents=True)
    analysis_path.write_text(
        json.dumps(
            {
                "analyzer": "trading_transcript_lexicon_v2",
                "trade_event_candidates": [
                    {
                        "candidate_id": 1,
                        "start_ms": 10_000,
                        "end_ms": 20_000,
                        "evidence_categories": ["instrument", "trade_direction"],
                        "execution_status": "unknown",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://evidence.mp4")
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Evidence test",
                metadata_json={
                    "transcript_analysis": {
                        "analysis_path": "processed/video_1/transcript_analysis.json"
                    }
                },
            )
            session.add(video)
            session.flush()
            session.add_all(
                [
                    VideoEvent(
                        video_id=video.id,
                        event_type="chart_ocr_observation",
                        timestamp_ms=12_000,
                        description="OCR chart labels",
                        payload={"candidates": [{"type": "symbol", "value": "XAUUSD"}]},
                    ),
                    VideoEvent(
                        video_id=video.id,
                        event_type="visual_change_candidate",
                        timestamp_ms=80_000,
                        description="Unrelated later visual change",
                        payload={},
                    ),
                    VideoEvent(
                        video_id=video.id,
                        event_type="speech_marker",
                        timestamp_ms=12_500,
                        description="Not a visual observation",
                        payload={},
                    ),
                ]
            )
            session.commit()
            video_id = video.id

        response = TestClient(app).get(
            f"/api/v1/videos/{video_id}/trade-evidence-timeline"
        )
        assert response.status_code == 200
        body = response.json()
        assert body["video_id"] == video_id
        assert body["analyzer"] == "trading_transcript_lexicon_v2"
        assert body["candidate_count"] == 1
        candidate = body["items"][0]
        assert candidate["candidate"]["candidate_id"] == 1
        assert candidate["review_status"] == "visual_evidence_available_unverified"
        assert candidate["execution_status"] == "unknown"
        assert [event["event_type"] for event in candidate["visual_evidence"]] == [
            "chart_ocr_observation"
        ]
        assert candidate["visual_evidence"][0]["timestamp_ms"] == 12_000
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_trade_evidence_timeline_requires_transcript_analysis():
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
        with Session(engine) as session:
            source = VideoSource(source_type="upload", source_uri="local-video://no-analysis.mp4")
            session.add(source)
            session.flush()
            video = Video(source_id=source.id, title="No analysis", metadata_json={})
            session.add(video)
            session.commit()
            video_id = video.id

        response = TestClient(app).get(
            f"/api/v1/videos/{video_id}/trade-evidence-timeline"
        )
        assert response.status_code == 409
        assert response.json()["detail"] == (
            "Analyze the transcript before requesting trade evidence."
        )
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
