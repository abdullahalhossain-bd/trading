"""Separate-process worker for durable YouTube source downloads."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import select

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.youtube_download_job import YouTubeDownloadJob
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.governance.audit import append_audit
from trading_intelligence.video.ffmpeg import FFmpegUnavailableError, MediaProcessingError
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.media_validation import validate_video_file
from trading_intelligence.video.storage import VideoStorage, VideoStorageError
from trading_intelligence.video.youtube import (
    YouTubeDownloadError,
    YouTubeUnavailableError,
    download_youtube_video,
)
from trading_intelligence.video.youtube_download_queue import (
    claim_next_youtube_download,
    complete_youtube_download,
    fail_youtube_download,
    heartbeat_youtube_download,
)

logger = logging.getLogger(__name__)
LEASE_SECONDS = 900


def make_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"[:128]


def _heartbeat_loop(
    job_id: int,
    worker_id: str,
    lease_seconds: int,
    stop_event: threading.Event,
    lease_lost: threading.Event,
    session_factory: Callable,
) -> None:
    while not stop_event.wait(max(2.0, lease_seconds / 3)):
        try:
            with session_factory() as session:
                alive = heartbeat_youtube_download(
                    session, job_id, worker_id, lease_seconds=lease_seconds
                )
            if not alive:
                lease_lost.set()
                logger.warning("Worker lost lease for YouTube download job %s", job_id)
                return
        except Exception:
            logger.exception("Could not renew YouTube download lease for job %s", job_id)


def _existing_video(source_url: str, session_factory: Callable) -> Video | None:
    with session_factory() as session:
        source = session.scalar(select(VideoSource).where(VideoSource.source_uri == source_url))
        if source is None:
            return None
        return session.scalar(select(Video).where(Video.source_id == source.id))


def run_once(
    worker_id: str,
    *,
    lease_seconds: int = LEASE_SECONDS,
    download_function: Callable | None = None,
) -> bool:
    """Claim and execute one download job; return False when no job is ready."""
    settings = get_settings()
    session_factory = get_session_factory()
    with session_factory() as session:
        job = claim_next_youtube_download(
            session, worker_id, lease_seconds=lease_seconds
        )
    if job is None:
        return False

    job_id = job.id
    source_url = job.source_url
    logger.info(
        "Worker %s claimed YouTube download %s (attempt %s/%s)",
        worker_id,
        job_id,
        job.attempts,
        job.max_attempts,
    )
    stop_event = threading.Event()
    lease_lost = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat_loop,
        args=(job_id, worker_id, lease_seconds, stop_event, lease_lost, session_factory),
        name=f"youtube-download-heartbeat-{job_id}",
        daemon=True,
    )
    heartbeat.start()
    stored = None

    try:
        storage = VideoStorage()
        storage.root.mkdir(parents=True, exist_ok=True)
        storage.ensure_available_space()
        existing_video = _existing_video(source_url, session_factory)
        if existing_video is not None:
            with session_factory() as session:
                processing_job, _ = enqueue_video_processing(
                    session, existing_video.id, retry_failed=True
                )
                complete_youtube_download(
                    session,
                    job_id,
                    worker_id,
                    video_id=existing_video.id,
                    result_json={
                        "video_id": existing_video.id,
                        "processing_job_id": processing_job.id,
                        "deduplicated": True,
                    },
                )
            return True

        downloader = download_function or download_youtube_video
        with TemporaryDirectory(prefix="youtube-download-", dir=storage.root) as temporary:
            metadata, downloaded_path = downloader(
                source_url,
                Path(temporary),
                max_size_bytes=storage.max_size_bytes,
            )
            media_probe = validate_video_file(downloaded_path)
            external_id = str(metadata["youtube_id"])
            with downloaded_path.open("rb") as stream:
                stored = storage.save_stream(stream, downloaded_path.name)

            if lease_lost.is_set():
                raise RuntimeError("YouTube download worker lease was lost before persistence.")

            with session_factory() as session:
                source = VideoSource(
                    source_type="youtube",
                    source_uri=source_url,
                    title=str(metadata["title"])[:512],
                    metadata_json={**metadata, "media_probe": media_probe},
                )
                session.add(source)
                session.flush()
                video = Video(
                    source_id=source.id,
                    external_id=external_id,
                    title=str(metadata["title"])[:512],
                    duration_ms=media_probe["duration_ms"],
                    status="stored",
                    storage_uri=stored.uri,
                    sha256=stored.sha256,
                    metadata_json={
                        "ingestion": {
                            "status": "stored",
                            "source": "youtube",
                            "size_bytes": stored.size_bytes,
                            "sha256": stored.sha256,
                            "youtube": metadata,
                            "media_validation": "passed",
                        },
                        "media_probe": media_probe,
                    },
                )
                session.add(video)
                session.flush()
                processing_job, _ = enqueue_video_processing(session, video.id)
                video_metadata = dict(video.metadata_json or {})
                video_metadata["processing_job_id"] = processing_job.id
                video.metadata_json = video_metadata
                append_audit(
                    session,
                    actor="youtube-download-worker",
                    action="video.youtube_imported",
                    entity_type="video",
                    entity_id=video.id,
                    details={
                        "youtube_id": external_id,
                        "size_bytes": stored.size_bytes,
                        "sha256": stored.sha256,
                        "processing_job_id": processing_job.id,
                        "youtube_download_job_id": job_id,
                    },
                )
                session.commit()
                video_id = video.id
                processing_job_id = processing_job.id

            stored_sha256 = stored.sha256
            stored = None
            with session_factory() as session:
                completed = complete_youtube_download(
                    session,
                    job_id,
                    worker_id,
                    video_id=video_id,
                    result_json={
                        "video_id": video_id,
                        "processing_job_id": processing_job_id,
                        "sha256": stored_sha256,
                    },
                )
            if not completed:
                logger.warning("YouTube download job %s completed after losing its lease", job_id)
    except Exception as exc:
        if stored is not None:
            stored.path.unlink(missing_ok=True)
        retryable = not isinstance(
            exc,
            (
                ValueError,
                FileNotFoundError,
                PermissionError,
                VideoStorageError,
                MediaProcessingError,
                FFmpegUnavailableError,
                YouTubeUnavailableError,
            ),
        )
        logger.exception("YouTube download job %s failed", job_id)
        with session_factory() as session:
            next_state = fail_youtube_download(
                session, job_id, worker_id, str(exc), retryable=retryable
            )
        logger.warning("YouTube download job %s transitioned to %s", job_id, next_state)
    finally:
        stop_event.set()
        heartbeat.join(timeout=max(2.0, lease_seconds / 3))
    return True


def run_worker(
    *,
    worker_id: str | None = None,
    poll_interval: float = 2.0,
    lease_seconds: int = LEASE_SECONDS,
    max_jobs: int | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    if poll_interval <= 0 or lease_seconds < 5:
        raise ValueError("poll_interval must be positive and lease_seconds at least 5.")
    identity = worker_id or make_worker_id()
    stopping = stop_event or threading.Event()
    processed = 0
    logger.info("YouTube download worker %s started", identity)
    while not stopping.is_set():
        if run_once(identity, lease_seconds=lease_seconds):
            processed += 1
            if max_jobs is not None and processed >= max_jobs:
                break
        else:
            stopping.wait(poll_interval)
    logger.info("YouTube download worker %s stopped after %s jobs", identity, processed)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the durable YouTube download worker.")
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--lease-seconds", type=int, default=LEASE_SECONDS)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, get_settings().log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    stop_event = threading.Event()
    signal.signal(signal.SIGINT, lambda *_args: stop_event.set())
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_args: stop_event.set())
    worker_id = args.worker_id or make_worker_id()
    if args.once:
        run_once(worker_id, lease_seconds=args.lease_seconds)
        return
    run_worker(
        worker_id=worker_id,
        poll_interval=args.poll_interval,
        lease_seconds=args.lease_seconds,
        max_jobs=args.max_jobs,
        stop_event=stop_event,
    )


if __name__ == "__main__":
    main()
