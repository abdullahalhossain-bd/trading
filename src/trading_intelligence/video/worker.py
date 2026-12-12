"""Separate-process worker for durable video processing jobs."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import threading
import uuid
from collections.abc import Callable

import psutil

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.video import Video
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.video.job_queue import (
    claim_next_video_job,
    complete_video_job,
    fail_video_job,
    heartbeat_video_job,
)
from trading_intelligence.video.pipeline import process_video_pipeline

logger = logging.getLogger(__name__)


def make_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"[:128]


def apply_cpu_affinity(cpu_cores: int) -> bool:
    """Restrict this worker process to a bounded number of logical CPUs."""
    if cpu_cores < 1:
        raise ValueError("cpu_cores must be at least 1.")
    process = psutil.Process()
    try:
        available = process.cpu_affinity()
        process.cpu_affinity(available[: min(cpu_cores, len(available))])
        return True
    except (AttributeError, NotImplementedError, psutil.Error):
        logger.warning("CPU affinity limits are unavailable on this operating system.")
        return False


def _memory_guard_loop(
    stop_event: threading.Event,
    max_ram_mb: int,
    *,
    interval_seconds: float = 2.0,
    process_factory: Callable = psutil.Process,
    kill_function: Callable = os.kill,
) -> None:
    if max_ram_mb < 1:
        raise ValueError("max_ram_mb must be positive.")
    process = process_factory()
    limit_bytes = max_ram_mb * 1024 * 1024
    while not stop_event.wait(interval_seconds):
        try:
            resident_bytes = process.memory_info().rss
            children = process.children(recursive=True)
            for child in children:
                try:
                    resident_bytes += child.memory_info().rss
                except psutil.Error:
                    continue
        except psutil.Error:
            logger.exception("Could not read worker process memory usage.")
            continue
        if resident_bytes > limit_bytes:
            logger.critical(
                "Worker RSS exceeded configured limit: %.1f MiB > %s MiB; "
                "terminating so the job lease can expire and recover.",
                resident_bytes / (1024 * 1024),
                max_ram_mb,
            )
            for child in children:
                try:
                    child.terminate()
                except psutil.Error:
                    continue
            kill_function(os.getpid(), signal.SIGTERM)
            return


def _heartbeat_loop(
    job_id: int,
    worker_id: str,
    lease_seconds: int,
    stop_event: threading.Event,
    lease_lost: threading.Event,
    session_factory: Callable,
) -> None:
    interval = max(1.0, lease_seconds / 3)
    while not stop_event.wait(interval):
        try:
            with session_factory() as session:
                alive = heartbeat_video_job(
                    session,
                    job_id,
                    worker_id,
                    lease_seconds=lease_seconds,
                )
            if not alive:
                lease_lost.set()
                logger.warning("Worker lost lease for video job %s", job_id)
                return
        except Exception:
            logger.exception("Could not renew lease for video job %s", job_id)


def run_once(
    worker_id: str,
    *,
    lease_seconds: int = 300,
    process_function: Callable[[int], object] | None = None,
    max_ram_mb: int | None = None,
) -> bool:
    """Claim and execute one job. Returns False when the queue has no ready job."""
    settings = get_settings()
    ram_limit = settings.video_job_max_ram_mb if max_ram_mb is None else max_ram_mb
    session_factory = get_session_factory()
    with session_factory() as session:
        job = claim_next_video_job(
            session,
            worker_id,
            lease_seconds=lease_seconds,
            max_concurrent_jobs=settings.video_job_max_concurrent,
        )
    if job is None:
        return False

    job_id = job.id
    video_id = job.video_id
    logger.info(
        "Worker %s claimed video job %s for video %s (attempt %s/%s)",
        worker_id,
        job_id,
        video_id,
        job.attempts,
        job.max_attempts,
    )

    stop_event = threading.Event()
    lease_lost = threading.Event()
    heartbeat = threading.Thread(
        target=_heartbeat_loop,
        args=(
            job_id,
            worker_id,
            lease_seconds,
            stop_event,
            lease_lost,
            session_factory,
        ),
        name=f"video-job-heartbeat-{job_id}",
        daemon=True,
    )
    heartbeat.start()
    resource_stop = threading.Event()
    memory_guard = threading.Thread(
        target=_memory_guard_loop,
        args=(resource_stop, ram_limit),
        name=f"video-job-memory-guard-{job_id}",
        daemon=True,
    )
    memory_guard.start()
    execute = process_function or process_video_pipeline

    try:
        if process_function is None:
            process_video_pipeline(video_id, job_id=job_id)
        else:
            execute(video_id)
        with session_factory() as session:
            video = session.get(Video, video_id)
            state = (
                ((video.metadata_json or {}).get("automatic_processing") or {})
                if video is not None
                else {}
            )
            if state.get("status") not in {"completed_needs_review", "completed"}:
                message = state.get("error") or (
                    f"Video pipeline ended without a completed state: {state.get('status')}"
                )
                if state.get("error_type") in {
                    "FileNotFoundError",
                    "PermissionError",
                    "ValueError",
                    "VideoIntegrityError",
                    "VideoStorageError",
                }:
                    raise ValueError(message)
                raise RuntimeError(message)
            completed = complete_video_job(
                session,
                job_id,
                worker_id,
                result_json={
                    "video_id": video_id,
                    "video_status": video.status,
                    "processing_status": state.get("status"),
                    "progress_percent": state.get("progress_percent", 100),
                },
            )
            if not completed:
                lease_lost.set()
                logger.warning("Job %s finished after its lease was lost", job_id)
    except Exception as exc:
        logger.exception("Video processing job %s failed", job_id)
        retryable = not isinstance(exc, (FileNotFoundError, PermissionError, ValueError))
        with session_factory() as session:
            next_state = fail_video_job(
                session,
                job_id,
                worker_id,
                str(exc),
                retryable=retryable,
            )
        logger.warning("Video job %s transitioned to %s", job_id, next_state)
    finally:
        resource_stop.set()
        memory_guard.join(timeout=3)
        stop_event.set()
        heartbeat.join(timeout=max(2.0, lease_seconds / 3))

    return True


def run_worker(
    *,
    worker_id: str | None = None,
    poll_interval: float | None = None,
    lease_seconds: int | None = None,
    max_jobs: int | None = None,
    stop_event: threading.Event | None = None,
    process_function: Callable[[int], object] | None = None,
) -> int:
    settings = get_settings()
    identity = worker_id or make_worker_id()
    apply_cpu_affinity(settings.video_job_cpu_cores)
    interval = settings.video_job_poll_interval_seconds if poll_interval is None else poll_interval
    lease = settings.video_job_lease_seconds if lease_seconds is None else lease_seconds
    if interval <= 0:
        raise ValueError("poll_interval must be positive.")
    if lease < 5:
        raise ValueError("lease_seconds must be at least 5.")

    stopping = stop_event or threading.Event()
    processed = 0
    logger.info("Video worker %s started (poll=%ss, lease=%ss)", identity, interval, lease)
    while not stopping.is_set():
        did_work = run_once(
            identity,
            lease_seconds=lease,
            process_function=process_function,
        )
        if did_work:
            processed += 1
            if max_jobs is not None and processed >= max_jobs:
                break
        else:
            stopping.wait(interval)
    logger.info("Video worker %s stopped after %s jobs", identity, processed)
    return processed


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run the durable video processing worker.")
    parser.add_argument("--worker-id", default=None)
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=settings.video_job_poll_interval_seconds,
    )
    parser.add_argument(
        "--lease-seconds",
        type=int,
        default=settings.video_job_lease_seconds,
    )
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    stop_event = threading.Event()
    signal.signal(signal.SIGINT, lambda *_args: stop_event.set())
    if hasattr(signal, "SIGTERM"):

        def terminate_worker(signum: int, _frame: object) -> None:
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, terminate_worker)

    worker_id = args.worker_id or make_worker_id()
    apply_cpu_affinity(settings.video_job_cpu_cores)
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
