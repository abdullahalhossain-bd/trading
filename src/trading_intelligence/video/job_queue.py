"""Transactional enqueue and lease-based operations for video processing jobs."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, case, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.mixins import utc_now
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.video_worker_slot import VideoWorkerSlot

PIPELINE_VERSION = "video-pipeline-v1"


def video_job_idempotency_key(video_id: int, pipeline_version: str = PIPELINE_VERSION) -> str:
    return f"video:{video_id}:pipeline:{pipeline_version}"


def enqueue_video_processing(
    session: Session,
    video_id: int,
    *,
    retry_failed: bool = False,
    max_attempts: int | None = None,
    pipeline_version: str = PIPELINE_VERSION,
) -> tuple[VideoProcessingJob, bool]:
    """Insert one job in the caller's transaction; return (job, created)."""
    configured_attempts = (
        get_settings().video_job_max_attempts if max_attempts is None else max_attempts
    )
    if (
        isinstance(configured_attempts, bool)
        or not isinstance(configured_attempts, int)
        or configured_attempts < 1
    ):
        raise ValueError("max_attempts must be a positive integer.")
    if (
        not isinstance(pipeline_version, str)
        or not pipeline_version.strip()
        or len(pipeline_version) > 64
    ):
        raise ValueError("pipeline_version must contain 1 to 64 characters.")
    key = video_job_idempotency_key(video_id, pipeline_version)
    existing = session.scalar(
        select(VideoProcessingJob).where(VideoProcessingJob.idempotency_key == key)
    )
    if existing is not None:
        if retry_failed and existing.status == "failed":
            existing.status = "queued"
            existing.attempts = 0
            existing.max_attempts = configured_attempts
            existing.available_at = utc_now()
            existing.lease_owner = None
            existing.lease_expires_at = None
            existing.heartbeat_at = None
            existing.started_at = None
            existing.finished_at = None
            existing.last_error = None
            existing.result_json = {}
            session.flush()
        return existing, False

    job = VideoProcessingJob(
        video_id=video_id,
        pipeline_version=pipeline_version,
        idempotency_key=key,
        status="queued",
        attempts=0,
        max_attempts=configured_attempts,
        available_at=utc_now(),
        result_json={},
    )
    try:
        # A savepoint makes a concurrent unique-key conflict recoverable without
        # rolling back the surrounding video/source/audit transaction.
        with session.begin_nested():
            session.add(job)
            session.flush()
        return job, True
    except IntegrityError:
        existing = session.scalar(
            select(VideoProcessingJob).where(VideoProcessingJob.idempotency_key == key)
        )
        if existing is None:
            raise
        if retry_failed and existing.status == "failed":
            existing.status = "queued"
            existing.attempts = 0
            existing.max_attempts = configured_attempts
            existing.available_at = utc_now()
            existing.lease_owner = None
            existing.lease_expires_at = None
            existing.heartbeat_at = None
            existing.started_at = None
            existing.finished_at = None
            existing.last_error = None
            existing.result_json = {}
            session.flush()
        return existing, False


def _eligible_job_clause(now: datetime):
    return or_(
        and_(
            VideoProcessingJob.status.in_({"queued", "retrying"}),
            VideoProcessingJob.available_at <= now,
        ),
        and_(
            VideoProcessingJob.status == "running",
            VideoProcessingJob.lease_expires_at.is_not(None),
            VideoProcessingJob.lease_expires_at <= now,
        ),
    )


def claim_next_video_job(
    session: Session,
    worker_id: str,
    *,
    lease_seconds: int = 300,
    max_concurrent_jobs: int | None = None,
    now: datetime | None = None,
) -> VideoProcessingJob | None:
    """Atomically claim one queued or expired-lease job across worker processes."""
    if not isinstance(worker_id, str) or not worker_id or len(worker_id) > 128:
        raise ValueError("worker_id must contain 1 to 128 characters.")
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds < 5:
        raise ValueError("lease_seconds must be an integer of at least 5.")
    current = now or datetime.now(UTC)
    max_slots = (
        get_settings().video_job_max_concurrent
        if max_concurrent_jobs is None
        else max_concurrent_jobs
    )
    if isinstance(max_slots, bool) or not isinstance(max_slots, int) or not 1 <= max_slots <= 4:
        raise ValueError("max_concurrent_jobs must be an integer between 1 and 4.")

    try:
        with session.begin_nested():
            for slot_number in range(1, max_slots + 1):
                if session.get(VideoWorkerSlot, slot_number) is None:
                    session.add(VideoWorkerSlot(slot_number=slot_number))
            session.flush()
    except IntegrityError:
        pass

    slot_eligible = or_(
        VideoWorkerSlot.lease_owner.is_(None),
        and_(
            VideoWorkerSlot.lease_expires_at.is_not(None),
            VideoWorkerSlot.lease_expires_at <= current,
        ),
    )
    candidate_slot = (
        select(VideoWorkerSlot.slot_number)
        .where(VideoWorkerSlot.slot_number <= max_slots, slot_eligible)
        .order_by(VideoWorkerSlot.slot_number)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    slot_number = session.execute(
        update(VideoWorkerSlot)
        .where(VideoWorkerSlot.slot_number == candidate_slot, slot_eligible)
        .values(
            lease_owner=worker_id,
            lease_expires_at=current + timedelta(seconds=lease_seconds),
            heartbeat_at=current,
        )
        .returning(VideoWorkerSlot.slot_number)
    ).scalar_one_or_none()
    if slot_number is None:
        session.rollback()
        return None

    eligible = _eligible_job_clause(current)
    candidate_id = (
        select(VideoProcessingJob.id)
        .where(eligible)
        .order_by(
            VideoProcessingJob.available_at,
            VideoProcessingJob.created_at,
            VideoProcessingJob.id,
        )
        .limit(1)
        .scalar_subquery()
    )
    statement = (
        update(VideoProcessingJob)
        .where(VideoProcessingJob.id == candidate_id, eligible)
        .values(
            status="running",
            attempts=VideoProcessingJob.attempts + 1,
            lease_owner=worker_id,
            lease_expires_at=current + timedelta(seconds=lease_seconds),
            heartbeat_at=current,
            started_at=case(
                (VideoProcessingJob.started_at.is_(None), current),
                else_=VideoProcessingJob.started_at,
            ),
            finished_at=None,
            last_error=None,
        )
        .returning(VideoProcessingJob.id)
    )
    job_id = session.execute(statement).scalar_one_or_none()
    if job_id is None:
        session.execute(
            update(VideoWorkerSlot)
            .where(
                VideoWorkerSlot.slot_number == slot_number,
                VideoWorkerSlot.lease_owner == worker_id,
            )
            .values(lease_owner=None, lease_expires_at=None, heartbeat_at=None)
        )
        session.commit()
        return None
    session.commit()
    return session.get(VideoProcessingJob, job_id)


def heartbeat_video_job(
    session: Session,
    job_id: int,
    worker_id: str,
    *,
    lease_seconds: int = 300,
    now: datetime | None = None,
) -> bool:
    current = now or datetime.now(UTC)
    result = session.execute(
        update(VideoProcessingJob)
        .where(
            VideoProcessingJob.id == job_id,
            VideoProcessingJob.status == "running",
            VideoProcessingJob.lease_owner == worker_id,
        )
        .values(
            heartbeat_at=current,
            lease_expires_at=current + timedelta(seconds=lease_seconds),
        )
    )
    slot_result = session.execute(
        update(VideoWorkerSlot)
        .where(VideoWorkerSlot.lease_owner == worker_id)
        .values(
            heartbeat_at=current,
            lease_expires_at=current + timedelta(seconds=lease_seconds),
        )
    )
    session.commit()
    return result.rowcount == 1 and slot_result.rowcount == 1


def retry_delay_seconds(
    attempts: int,
    *,
    base_seconds: int = 15,
    max_seconds: int = 900,
    random_value: float | None = None,
) -> float:
    """Exponential retry delay with bounded jitter."""
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("attempts must be a positive integer.")
    if isinstance(base_seconds, bool) or not isinstance(base_seconds, int) or base_seconds < 1:
        raise ValueError("base_seconds must be a positive integer.")
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, int) or max_seconds < 1:
        raise ValueError("max_seconds must be a positive integer.")
    delay = min(max_seconds, base_seconds * (2 ** (attempts - 1)))
    jitter = random.random() if random_value is None else random_value
    return delay + max(0.0, min(1.0, jitter)) * min(30, base_seconds)


def complete_video_job(
    session: Session,
    job_id: int,
    worker_id: str,
    *,
    result_json: dict | None = None,
    now: datetime | None = None,
) -> bool:
    current = now or datetime.now(UTC)
    result = session.execute(
        update(VideoProcessingJob)
        .where(
            VideoProcessingJob.id == job_id,
            VideoProcessingJob.status == "running",
            VideoProcessingJob.lease_owner == worker_id,
        )
        .values(
            status="completed",
            finished_at=current,
            lease_owner=None,
            lease_expires_at=None,
            heartbeat_at=current,
            last_error=None,
            result_json=result_json or {},
        )
    )
    if result.rowcount == 1:
        session.execute(
            update(VideoWorkerSlot)
            .where(VideoWorkerSlot.lease_owner == worker_id)
            .values(lease_owner=None, lease_expires_at=None, heartbeat_at=None)
        )
    session.commit()
    return result.rowcount == 1


def fail_video_job(
    session: Session,
    job_id: int,
    worker_id: str,
    error: str,
    *,
    retryable: bool = True,
    now: datetime | None = None,
    delay_seconds: float | None = None,
) -> str | None:
    """Mark a job retrying or failed; return the resulting state or None if lease was lost."""
    current = now or datetime.now(UTC)
    job = session.scalar(
        select(VideoProcessingJob).where(
            VideoProcessingJob.id == job_id,
            VideoProcessingJob.status == "running",
            VideoProcessingJob.lease_owner == worker_id,
        )
    )
    if job is None:
        session.rollback()
        return None

    can_retry = retryable and job.attempts < job.max_attempts
    job.status = "retrying" if can_retry else "failed"
    job.last_error = error[:4000]
    job.lease_owner = None
    job.lease_expires_at = None
    job.heartbeat_at = current
    if can_retry:
        delay = delay_seconds
        if delay is None:
            delay = retry_delay_seconds(job.attempts)
        job.available_at = current + timedelta(seconds=max(0.0, delay))
        job.finished_at = None
    else:
        job.finished_at = current
    session.execute(
        update(VideoWorkerSlot)
        .where(VideoWorkerSlot.lease_owner == worker_id)
        .values(lease_owner=None, lease_expires_at=None, heartbeat_at=None)
    )
    session.commit()
    return job.status
