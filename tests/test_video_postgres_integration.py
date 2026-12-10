import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.models.video import Video, VideoSource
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

        try:
            with factory() as session:
                job_ids = []
                for index in range(4):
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
                with factory() as session:
                    job = claim_next_video_job(
                        session,
                        worker_id,
                        lease_seconds=60,
                        max_concurrent_jobs=2,
                        now=now,
                    )
                    return job.id if job else None

            with ThreadPoolExecutor(max_workers=2) as pool:
                claimed = list(pool.map(claim, ["postgres-worker-a", "postgres-worker-b"]))

            claimed_ids = [job_id for job_id in claimed if job_id is not None]
            assert len(claimed_ids) == 2
            assert len(set(claimed_ids)) == 2
            assert set(claimed_ids).issubset(set(job_ids))

            with factory() as session:
                for job_id, worker_id in zip(
                    claimed_ids,
                    ["postgres-worker-a", "postgres-worker-b"],
                    strict=True,
                ):
                    assert complete_video_job(session, job_id, worker_id, now=now)
        finally:
            engine.dispose()
    finally:
        get_settings.cache_clear()
