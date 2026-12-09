from fastapi import BackgroundTasks
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.video_processing_routes import (
    get_video_processing_status,
    start_video_processing,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.video.pipeline import process_video_pipeline


def _database():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return engine


def test_start_video_processing_queues_worker_and_status_is_pollable():
    engine = _database()
    try:
        with Session(engine, expire_on_commit=False) as session:
            source = VideoSource(
                source_type="youtube",
                source_uri="https://www.youtube.com/watch?v=sample123",
                title="Sample",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                external_id="sample123",
                title="Sample",
                status="stored",
                storage_uri="local-video://sample.mp4",
                metadata_json={},
            )
            session.add(video)
            session.commit()

            tasks = BackgroundTasks()
            result = start_video_processing(video.id, tasks, session)
            assert result == {"video_id": video.id, "status": "queued"}
            assert len(tasks.tasks) == 1
            assert tasks.tasks[0].func is process_video_pipeline
            assert tasks.tasks[0].args == (video.id,)

            status = get_video_processing_status(video.id, session)
            assert status["processing"]["status"] == "not_started"
            assert status["processing"]["progress_percent"] == 0
    finally:
        engine.dispose()


def test_start_video_processing_rejects_missing_video():
    engine = _database()
    try:
        with Session(engine) as session:
            try:
                start_video_processing(404, BackgroundTasks(), session)
            except Exception as exc:
                assert getattr(exc, "status_code", None) == 404
            else:
                raise AssertionError("Expected missing video to return HTTP 404.")
    finally:
        engine.dispose()


def test_progress_retry_resets_stale_timestamps_and_error():
    from trading_intelligence.video.pipeline import _progress

    engine = _database()
    try:
        with Session(engine, expire_on_commit=False) as session:
            source = VideoSource(
                source_type="youtube",
                source_uri="https://www.youtube.com/watch?v=retry123",
                title="Retry",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                external_id="retry123",
                title="Retry",
                status="stored",
                storage_uri="local-video://retry.mp4",
                metadata_json={
                    "automatic_processing": {
                        "status": "failed",
                        "started_at": "old-start",
                        "finished_at": "old-finish",
                        "error": "old-error",
                    }
                },
            )
            session.add(video)
            session.commit()

            _progress(session, video.id, "processing", "probe", [])

            state = session.get(Video, video.id).metadata_json["automatic_processing"]
            assert state["status"] == "processing"
            assert state["started_at"] != "old-start"
            assert "finished_at" not in state
            assert state["error"] is None
    finally:
        engine.dispose()
