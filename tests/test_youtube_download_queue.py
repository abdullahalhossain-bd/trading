from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.youtube_download_job import YouTubeDownloadJob
from trading_intelligence.video.youtube_download_queue import (
    claim_next_youtube_download,
    complete_youtube_download,
    enqueue_youtube_download,
    fail_youtube_download,
    heartbeat_youtube_download,
)


def _factory(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'youtube-download-queue.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(bind=engine, expire_on_commit=False)


def test_download_queue_is_idempotent_and_claims_jobs(tmp_path):
    engine, factory = _factory(tmp_path)
    try:
        with factory() as session:
            first, created = enqueue_youtube_download(
                session, "https://www.youtube.com/watch?v=abc123"
            )
            session.commit()
            job_id = first.id
            assert created is True

        with factory() as session:
            second, created = enqueue_youtube_download(
                session, "https://www.youtube.com/watch?v=abc123"
            )
            session.commit()
            assert second.id == job_id
            assert created is False

        with factory() as session:
            claimed = claim_next_youtube_download(session, "worker-a", lease_seconds=30)
            assert claimed is not None
            assert claimed.id == job_id
            assert claimed.status == "running"
            assert claimed.attempts == 1

        with factory() as session:
            assert claim_next_youtube_download(session, "worker-b", lease_seconds=30) is None
    finally:
        engine.dispose()


def test_download_queue_heartbeat_and_completion(tmp_path):
    engine, factory = _factory(tmp_path)
    try:
        with factory() as session:
            job, _ = enqueue_youtube_download(
                session, "https://www.youtube.com/watch?v=abc123"
            )
            session.commit()
            job_id = job.id
        with factory() as session:
            claim_next_youtube_download(session, "worker-a", lease_seconds=30)
        with factory() as session:
            assert heartbeat_youtube_download(session, job_id, "worker-a", lease_seconds=30)
        with factory() as session:
            source = VideoSource(
                source_type="youtube",
                source_uri="https://www.youtube.com/watch?v=abc123",
                title="Queue test",
                metadata_json={},
            )
            session.add(source)
            session.flush()
            video = Video(
                source_id=source.id,
                title="Queue test",
                status="stored",
                storage_uri="local-video://queue-test.mp4",
                metadata_json={},
            )
            session.add(video)
            session.flush()
            video_id = video.id
            assert complete_youtube_download(
                session,
                job_id,
                "worker-a",
                video_id=video_id,
                result_json={"processing_job_id": 29},
            )
        with factory() as session:
            job = session.get(YouTubeDownloadJob, job_id)
            assert job.status == "completed"
            assert job.video_id == video_id
            assert job.result_json["processing_job_id"] == 29
            assert job.lease_owner is None
    finally:
        engine.dispose()


def test_download_queue_retries_and_recovers_expired_lease(tmp_path):
    engine, factory = _factory(tmp_path)
    try:
        with factory() as session:
            job, _ = enqueue_youtube_download(
                session, "https://www.youtube.com/watch?v=abc123"
            )
            session.commit()
            job_id = job.id
        with factory() as session:
            claim_next_youtube_download(session, "worker-a", lease_seconds=5)
        with factory() as session:
            assert fail_youtube_download(
                session, job_id, "worker-a", "temporary network error"
            ) == "retrying"
            job = session.get(YouTubeDownloadJob, job_id)
            job.available_at = datetime.now(UTC) - timedelta(seconds=1)
            session.commit()
        with factory() as session:
            claimed = claim_next_youtube_download(session, "worker-b", lease_seconds=30)
            assert claimed is not None
            assert claimed.id == job_id
            assert claimed.attempts == 2
            assert claimed.lease_owner == "worker-b"
    finally:
        engine.dispose()
