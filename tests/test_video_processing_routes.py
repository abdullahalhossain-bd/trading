from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.video_processing_routes import (
    get_video_job_status,
    get_video_processing_status,
    start_video_processing,
)
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob


def _database():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return engine


def test_start_video_processing_persists_one_idempotent_job_and_status_is_pollable():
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

            first = start_video_processing(video.id, session)
            second = start_video_processing(video.id, session)
            assert first["status"] == "queued"
            assert first["created"] is True
            assert second["job_id"] == first["job_id"]
            assert second["created"] is False
            assert second["already_active"] is True

            jobs = list(session.scalars(select(VideoProcessingJob)).all())
            assert len(jobs) == 1
            assert jobs[0].status == "queued"

            status = get_video_processing_status(video.id, session)
            assert status["processing"]["status"] == "not_started"
            assert status["processing"]["progress_percent"] == 0
            assert status["job"]["job_id"] == first["job_id"]
            assert status["job"]["status"] == "queued"

            job_status = get_video_job_status(first["job_id"], session)
            assert job_status["video_id"] == video.id
            assert job_status["attempts"] == 0
    finally:
        engine.dispose()


def test_start_video_processing_rejects_missing_video():
    engine = _database()
    try:
        with Session(engine) as session:
            try:
                start_video_processing(404, session)
            except Exception as exc:
                assert getattr(exc, "status_code", None) == 404
            else:
                raise AssertionError("Expected missing video to return HTTP 404.")
    finally:
        engine.dispose()


def test_start_video_processing_rejects_video_without_storage():
    engine = _database()
    try:
        with Session(engine) as session:
            source = VideoSource(
                source_type="upload",
                source_uri="local-video://missing.mp4",
                title="Missing",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Missing",
                status="stored",
                storage_uri=None,
                metadata_json={},
            )
            session.add(video)
            session.commit()
            try:
                start_video_processing(video.id, session)
            except Exception as exc:
                assert getattr(exc, "status_code", None) == 409
            else:
                raise AssertionError("Expected missing storage to return HTTP 409.")
            assert session.scalars(select(VideoProcessingJob)).all() == []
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
