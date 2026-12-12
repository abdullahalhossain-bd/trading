import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.video_worker_slot import VideoWorkerSlot
from trading_intelligence.video.job_queue import (
    claim_next_video_job,
    complete_video_job,
    enqueue_video_processing,
)


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"),
    reason="TEST_POSTGRES_URL is only configured in PostgreSQL integration CI.",
)
def test_postgres_migrations_and_concurrent_atomic_job_claims(monkeypatch):
    database_url = os.environ["TEST_POSTGRES_URL"]
    monkeypatch.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    try:
        command.upgrade(Config("alembic.ini"), "head")
        engine = create_engine(database_url, pool_pre_ping=True)
        factory = sessionmaker(bind=engine, expire_on_commit=False)
        now = datetime.now(UTC)
        marker = uuid.uuid4().hex
        worker_ids = [f"postgres-stress-worker-{index}" for index in range(8)]
        max_slots = 4

        try:
            with factory() as session:
                job_ids = []
                for index in range(len(worker_ids)):
                    identity = f"{marker}-{index}"
                    source = VideoSource(
                        source_type="upload",
                        source_uri=f"postgres-test://{identity}",
                        title=identity,
                        metadata_json={},
                    )
                    session.add(source)
                    session.flush()
                    video = Video(
                        source_id=source.id,
                        title=identity,
                        status="stored",
                        storage_uri=f"local-video://{identity}.mp4",
                        sha256=uuid.uuid5(uuid.NAMESPACE_URL, identity).hex * 2,
                        metadata_json={},
                    )
                    session.add(video)
                    session.flush()
                    job, _ = enqueue_video_processing(session, video.id)
                    job.available_at = now - timedelta(seconds=1)
                    job_ids.append(job.id)
                session.commit()

            def claim(worker_id: str):
                # SKIP LOCKED may legitimately miss a slot that is momentarily locked;
                # retry briefly so transient contention is not mistaken for exhausted capacity.
                for _attempt in range(20):
                    with factory() as session:
                        job = claim_next_video_job(
                            session,
                            worker_id,
                            lease_seconds=60,
                            max_concurrent_jobs=max_slots,
                            now=now,
                        )
                    if job is not None:
                        return worker_id, job.id
                    time.sleep(0.01)
                return worker_id, None

            # Eight independent DB sessions contend for four globally leased slots.
            with ThreadPoolExecutor(max_workers=len(worker_ids)) as pool:
                first_wave = list(pool.map(claim, worker_ids))

            first_claims = [(worker_id, job_id) for worker_id, job_id in first_wave if job_id]
            first_ids = [job_id for _worker_id, job_id in first_claims]
            assert len(first_claims) == max_slots
            assert len(set(first_ids)) == max_slots
            assert set(first_ids).issubset(set(job_ids))

            with factory() as session:
                active_slots = session.scalar(
                    select(func.count())
                    .select_from(VideoWorkerSlot)
                    .where(VideoWorkerSlot.lease_owner.is_not(None))
                )
                running_jobs = session.scalar(
                    select(func.count())
                    .select_from(VideoProcessingJob)
                    .where(
                        VideoProcessingJob.status == "running",
                        VideoProcessingJob.id.in_(job_ids),
                    )
                )
                assert active_slots == max_slots
                assert running_jobs == max_slots

            with ThreadPoolExecutor(max_workers=max_slots) as pool:
                completions = list(
                    pool.map(
                        lambda pair: complete_in_session(factory, pair[1], pair[0], now),
                        first_claims,
                    )
                )
            assert all(completions)

            # Released slots must admit the remaining jobs; no job may be claimed twice.
            remaining_workers = [f"postgres-second-wave-{index}" for index in range(4)]
            second_wave = [claim(worker_id) for worker_id in remaining_workers]
            second_claims = [(worker_id, job_id) for worker_id, job_id in second_wave if job_id]
            second_ids = [job_id for _worker_id, job_id in second_claims]
            assert len(second_claims) == max_slots
            assert len(set(first_ids + second_ids)) == len(first_ids + second_ids) == len(job_ids)
            assert set(first_ids + second_ids) == set(job_ids)

            with ThreadPoolExecutor(max_workers=max_slots) as pool:
                completions = list(
                    pool.map(
                        lambda pair: complete_in_session(factory, pair[1], pair[0], now),
                        second_claims,
                    )
                )
            assert all(completions)
        finally:
            engine.dispose()
    finally:
        get_settings.cache_clear()


def complete_in_session(factory, job_id: int, worker_id: str, now: datetime) -> bool:
    with factory() as session:
        return complete_video_job(session, job_id, worker_id, now=now)
