"""Durable enqueue, lease, heartbeat, and retry operations for YouTube downloads."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.mixins import utc_now
from trading_intelligence.database.models.youtube_download_job import YouTubeDownloadJob
from trading_intelligence.video.job_queue import retry_delay_seconds


def enqueue_youtube_download(
    session: Session,
    source_url: str,
    *,
    retry_failed: bool = True,
) -> tuple[YouTubeDownloadJob, bool]:
    """Create one durable source-download job per canonical URL."""
    if (
        not isinstance(source_url, str)
        or not source_url.startswith("https://")
        or len(source_url) > 2048
    ):
        raise ValueError("A canonical HTTPS YouTube URL is required.")
    job = session.scalar(
        select(YouTubeDownloadJob).where(YouTubeDownloadJob.source_url == source_url)
    )
    if job is not None:
        if retry_failed and job.status == "failed":
            job.status = "queued"
            job.attempts = 0
            job.max_attempts = get_settings().video_job_max_attempts
            job.available_at = utc_now()
            job.lease_owner = None
            job.lease_expires_at = None
            job.heartbeat_at = None
            job.started_at = None
            job.finished_at = None
            job.last_error = None
            job.video_id = None
            job.result_json = {}
            session.flush()
            return job, True
        return job, False

    job = YouTubeDownloadJob(
        source_url=source_url,
        status="queued",
        attempts=0,
        max_attempts=get_settings().video_job_max_attempts,
        available_at=utc_now(),
        result_json={},
    )
    try:
        with session.begin_nested():
            session.add(job)
            session.flush()
        return job, True
    except IntegrityError:
        existing = session.scalar(
            select(YouTubeDownloadJob).where(YouTubeDownloadJob.source_url == source_url)
        )
        if existing is None:
            raise
        return existing, False


def claim_next_youtube_download(
    session: Session,
    worker_id: str,
    *,
    lease_seconds: int = 900,
    now: datetime | None = None,
) -> YouTubeDownloadJob | None:
    """Claim the oldest eligible job, recovering expired worker leases."""
    if not worker_id or len(worker_id) > 128:
        raise ValueError("worker_id must contain 1 to 128 characters.")
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or lease_seconds < 5:
        raise ValueError("lease_seconds must be an integer of at least 5.")
    current = now or datetime.now(UTC)
    eligible = and_(
        YouTubeDownloadJob.attempts < YouTubeDownloadJob.max_attempts,
        or_(
            and_(
                YouTubeDownloadJob.status.in_({"queued", "retrying"}),
                YouTubeDownloadJob.available_at <= current,
            ),
            and_(
                YouTubeDownloadJob.status == "running",
                YouTubeDownloadJob.lease_expires_at.is_not(None),
                YouTubeDownloadJob.lease_expires_at <= current,
            ),
        ),
    )
    session.execute(
        update(YouTubeDownloadJob)
        .where(
            YouTubeDownloadJob.status == "running",
            YouTubeDownloadJob.lease_expires_at.is_not(None),
            YouTubeDownloadJob.lease_expires_at <= current,
            YouTubeDownloadJob.attempts >= YouTubeDownloadJob.max_attempts,
        )
        .values(
            status="failed",
            finished_at=current,
            lease_owner=None,
            lease_expires_at=None,
            last_error="Worker lease expired after the final download attempt.",
        )
    )
    job = session.scalar(
        select(YouTubeDownloadJob)
        .where(eligible)
        .order_by(YouTubeDownloadJob.available_at, YouTubeDownloadJob.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if job is None:
        session.commit()
        return None
    job.status = "running"
    job.attempts += 1
    job.lease_owner = worker_id
    job.lease_expires_at = current + timedelta(seconds=lease_seconds)
    job.heartbeat_at = current
    job.started_at = job.started_at or current
    job.finished_at = None
    job.last_error = None
    session.commit()
    session.refresh(job)
    return job


def heartbeat_youtube_download(
    session: Session,
    job_id: int,
    worker_id: str,
    *,
    lease_seconds: int = 900,
) -> bool:
    job = session.get(YouTubeDownloadJob, job_id)
    if job is None or job.status != "running" or job.lease_owner != worker_id:
        session.rollback()
        return False
    now = datetime.now(UTC)
    job.heartbeat_at = now
    job.lease_expires_at = now + timedelta(seconds=lease_seconds)
    session.commit()
    return True


def complete_youtube_download(
    session: Session,
    job_id: int,
    worker_id: str,
    *,
    video_id: int,
    result_json: dict,
) -> bool:
    job = session.get(YouTubeDownloadJob, job_id)
    if job is None or job.status != "running" or job.lease_owner != worker_id:
        session.rollback()
        return False
    now = datetime.now(UTC)
    job.status = "completed"
    job.video_id = video_id
    job.result_json = result_json
    job.finished_at = now
    job.heartbeat_at = now
    job.lease_owner = None
    job.lease_expires_at = None
    job.last_error = None
    session.commit()
    return True


def fail_youtube_download(
    session: Session,
    job_id: int,
    worker_id: str,
    error: str,
    *,
    retryable: bool = True,
) -> str:
    job = session.get(YouTubeDownloadJob, job_id)
    if job is None or job.status != "running" or job.lease_owner != worker_id:
        session.rollback()
        return "lease_lost"
    now = datetime.now(UTC)
    job.last_error = error[:4000]
    job.lease_owner = None
    job.lease_expires_at = None
    job.heartbeat_at = now
    if retryable and job.attempts < job.max_attempts:
        job.status = "retrying"
        job.available_at = now + timedelta(
            seconds=retry_delay_seconds(job.attempts, base_seconds=30, max_seconds=1800)
        )
    else:
        job.status = "failed"
        job.finished_at = now
    session.commit()
    return job.status
