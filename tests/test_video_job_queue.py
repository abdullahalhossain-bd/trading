import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.video_worker_slot import VideoWorkerSlot
from trading_intelligence.video.job_queue import (
    claim_next_video_job,
    complete_video_job,
    enqueue_video_processing,
    fail_video_job,
    heartbeat_video_job,
)


def _database(tmp_path=None):
    if tmp_path is None:
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    else:
        engine = create_engine(
            f"sqlite:///{tmp_path / 'jobs.db'}",
            connect_args={"check_same_thread": False, "timeout": 10},
        )
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(VideoWorkerSlot(slot_number=index) for index in range(1, 5))
        session.commit()
    return engine


def _create_video(session: Session, name: str = "sample") -> Video:
    source = VideoSource(
        source_type="upload",
        source_uri=f"local-video://{name}.mp4",
        title=name,
        metadata_json={},
    )
    session.add(source)
    session.flush()
    video = Video(
        source_id=source.id,
        title=name,
        status="stored",
        storage_uri=f"local-video://{name}.mp4",
        sha256=hashlib.sha256(name.encode()).hexdigest(),
        metadata_json={},
    )
    session.add(video)
    session.flush()
    return video


def test_enqueue_is_idempotent_for_video_and_pipeline_version():
    engine = _database()
    try:
        with Session(engine, expire_on_commit=False) as session:
            video = _create_video(session)
            first, created = enqueue_video_processing(session, video.id)
            second, created_again = enqueue_video_processing(session, video.id)
            session.commit()

            assert created is True
            assert created_again is False
            assert first.id == second.id
            assert first.idempotency_key == f"video:{video.id}:pipeline:video-pipeline-v1"
            assert len(session.scalars(select(VideoProcessingJob)).all()) == 1
    finally:
        engine.dispose()


def test_versioned_reanalysis_jobs_are_idempotent_and_distinct():
    engine = _database()
    try:
        with Session(engine, expire_on_commit=False) as session:
            video = _create_video(session)
            first, created = enqueue_video_processing(
                session,
                video.id,
                pipeline_version="zone-review-v1-abc123",
            )
            duplicate, duplicate_created = enqueue_video_processing(
                session,
                video.id,
                pipeline_version="zone-review-v1-abc123",
            )
            second, second_created = enqueue_video_processing(
                session,
                video.id,
                pipeline_version="zone-review-v2-def456",
            )
            session.commit()

            assert created is True
            assert duplicate_created is False
            assert second_created is True
            assert first.id == duplicate.id
            assert first.id != second.id
            assert first.pipeline_version == "zone-review-v1-abc123"
            assert second.pipeline_version == "zone-review-v2-def456"
            assert len(session.scalars(select(VideoProcessingJob)).all()) == 2
    finally:
        engine.dispose()


def test_claim_lease_heartbeat_and_expired_lease_recovery():
    engine = _database()
    now = datetime(2026, 12, 10, 6, 0, tzinfo=UTC)
    try:
        with Session(engine) as session:
            video = _create_video(session)
            job, _ = enqueue_video_processing(session, video.id)
            job.available_at = now - timedelta(seconds=1)
            session.commit()
            job_id = job.id

        with Session(engine) as session:
            first = claim_next_video_job(session, "worker-a", lease_seconds=30, now=now)
            assert first is not None
            assert first.id == job_id
            assert first.status == "running"
            assert first.attempts == 1

        with Session(engine) as session:
            assert (
                claim_next_video_job(
                    session,
                    "worker-b",
                    lease_seconds=30,
                    now=now + timedelta(seconds=15),
                )
                is None
            )

        with Session(engine) as session:
            assert heartbeat_video_job(
                session,
                job_id,
                "worker-a",
                lease_seconds=30,
                now=now + timedelta(seconds=20),
            )

        with Session(engine) as session:
            assert (
                claim_next_video_job(
                    session,
                    "worker-b",
                    lease_seconds=30,
                    now=now + timedelta(seconds=40),
                )
                is None
            )

        with Session(engine) as session:
            assert not heartbeat_video_job(
                session,
                job_id,
                "worker-b",
                lease_seconds=30,
                now=now + timedelta(seconds=41),
            )
            reclaimed = claim_next_video_job(
                session,
                "worker-b",
                lease_seconds=30,
                now=now + timedelta(seconds=51),
            )
            assert reclaimed is not None
            assert reclaimed.id == job_id
            assert reclaimed.lease_owner == "worker-b"
            assert reclaimed.attempts == 2
    finally:
        engine.dispose()


def test_retry_delay_and_terminal_failure_after_max_attempts():
    engine = _database()
    now = datetime(2026, 12, 10, 6, 0, tzinfo=UTC)
    try:
        with Session(engine) as session:
            video = _create_video(session)
            job, _ = enqueue_video_processing(session, video.id, max_attempts=1)
            job.available_at = now - timedelta(seconds=1)
            session.commit()
            job_id = job.id

        with Session(engine) as session:
            claimed = claim_next_video_job(session, "worker-a", now=now)
            assert claimed is not None
            state = fail_video_job(
                session,
                job_id,
                "worker-a",
                "permanent test failure",
                now=now,
            )
            assert state == "failed"

        with Session(engine) as session:
            job = session.get(VideoProcessingJob, job_id)
            assert job.status == "failed"
            assert job.last_error == "permanent test failure"
            reset, created = enqueue_video_processing(
                session, job.video_id, retry_failed=True, max_attempts=2
            )
            session.commit()
            assert created is False
            assert reset.status == "queued"
            assert reset.attempts == 0
            assert reset.max_attempts == 2
            assert reset.last_error is None
    finally:
        engine.dispose()


def test_completion_requires_current_lease_owner():
    engine = _database()
    try:
        with Session(engine) as session:
            video = _create_video(session)
            job, _ = enqueue_video_processing(session, video.id)
            session.commit()
            job_id = job.id

        with Session(engine) as session:
            claim_next_video_job(session, "worker-a", lease_seconds=30)
        with Session(engine) as session:
            assert not complete_video_job(session, job_id, "worker-b")
        with Session(engine) as session:
            assert complete_video_job(session, job_id, "worker-a", result_json={"ready": True})
        with Session(engine) as session:
            job = session.get(VideoProcessingJob, job_id)
            assert job.status == "completed"
            assert job.result_json == {"ready": True}
            assert job.lease_owner is None
    finally:
        engine.dispose()


def test_concurrent_workers_cannot_claim_the_same_job(tmp_path):
    engine = _database(tmp_path)
    try:
        with Session(engine) as session:
            video = _create_video(session)
            job, _ = enqueue_video_processing(session, video.id)
            now = datetime.now(UTC)
            job.available_at = now - timedelta(seconds=1)
            session.commit()

        barrier = Barrier(3)

        def claim(worker_id: str):
            with Session(engine) as session:
                barrier.wait()
                job = claim_next_video_job(
                    session,
                    worker_id,
                    lease_seconds=60,
                    now=now,
                )
                return job.id if job else None

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(claim, "worker-a"), pool.submit(claim, "worker-b")]
            barrier.wait()
            claimed = [future.result() for future in futures]

        assert sum(item is not None for item in claimed) == 1
    finally:
        engine.dispose()


def test_global_worker_capacity_limits_concurrent_jobs(tmp_path):
    engine = _database(tmp_path)
    now = datetime.now(UTC)
    try:
        with Session(engine) as session:
            first_video = _create_video(session, "capacity-a")
            second_video = _create_video(session, "capacity-b")
            first_job, _ = enqueue_video_processing(session, first_video.id)
            second_job, _ = enqueue_video_processing(session, second_video.id)
            first_job.available_at = now - timedelta(seconds=1)
            second_job.available_at = now - timedelta(seconds=1)
            session.commit()
            first_job_id, second_job_id = first_job.id, second_job.id

        with Session(engine) as session:
            first_claim = claim_next_video_job(
                session,
                "worker-a",
                lease_seconds=60,
                max_concurrent_jobs=1,
                now=now,
            )
            assert first_claim is not None
            assert first_claim.id == first_job_id

        with Session(engine) as session:
            assert (
                claim_next_video_job(
                    session,
                    "worker-b",
                    lease_seconds=60,
                    max_concurrent_jobs=1,
                    now=now,
                )
                is None
            )

        with Session(engine) as session:
            assert complete_video_job(session, first_job_id, "worker-a", now=now)

        with Session(engine) as session:
            second_claim = claim_next_video_job(
                session,
                "worker-b",
                lease_seconds=60,
                max_concurrent_jobs=1,
                now=now + timedelta(seconds=1),
            )
            assert second_claim is not None
            assert second_claim.id == second_job_id
    finally:
        engine.dispose()


def test_configured_two_worker_slots_allow_two_distinct_jobs(tmp_path):
    engine = _database(tmp_path)
    now = datetime.now(UTC)
    try:
        with Session(engine) as session:
            first_video = _create_video(session, "parallel-a")
            second_video = _create_video(session, "parallel-b")
            first_job, _ = enqueue_video_processing(session, first_video.id)
            second_job, _ = enqueue_video_processing(session, second_video.id)
            first_job.available_at = now - timedelta(seconds=1)
            second_job.available_at = now - timedelta(seconds=1)
            session.commit()
            expected_ids = {first_job.id, second_job.id}

        with Session(engine) as session:
            first = claim_next_video_job(session, "worker-a", max_concurrent_jobs=2, now=now)
        with Session(engine) as session:
            second = claim_next_video_job(session, "worker-b", max_concurrent_jobs=2, now=now)

        assert first is not None and second is not None
        assert {first.id, second.id} == expected_ids
    finally:
        engine.dispose()


def test_retry_delay_rejects_non_integer_and_non_positive_limits():
    import pytest

    from trading_intelligence.video.job_queue import retry_delay_seconds

    for kwargs in (
        {"attempts": True},
        {"attempts": 1.5},
        {"attempts": 1, "base_seconds": 0},
        {"attempts": 1, "base_seconds": 1.5},
        {"attempts": 1, "max_seconds": -1},
        {"attempts": 1, "max_seconds": True},
    ):
        with pytest.raises(ValueError):
            retry_delay_seconds(**kwargs)


def test_claim_rejects_invalid_worker_and_lease_limits():
    import pytest

    engine = _database()
    try:
        for worker_id, lease_seconds, max_concurrent_jobs in (
            (True, 30, 1),
            ("worker", 5.5, 1),
            ("worker", 30, 1.5),
            ("worker", 30, True),
        ):
            with Session(engine) as session:
                with pytest.raises(ValueError):
                    claim_next_video_job(
                        session,
                        worker_id,
                        lease_seconds=lease_seconds,
                        max_concurrent_jobs=max_concurrent_jobs,
                    )
    finally:
        engine.dispose()
