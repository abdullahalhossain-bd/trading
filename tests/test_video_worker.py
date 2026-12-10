from datetime import UTC, datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video import worker


def _setup(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'worker.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        source = VideoSource(
            source_type="upload",
            source_uri="local-video://worker.mp4",
            title="Worker",
            metadata_json={},
        )
        session.add(source)
        session.flush()
        video = Video(
            source_id=source.id,
            title="Worker",
            status="stored",
            storage_uri="local-video://worker.mp4",
            metadata_json={},
        )
        session.add(video)
        session.flush()
        job, _ = enqueue_video_processing(session, video.id)
        session.commit()
        return engine, factory, video.id, job.id


def test_worker_executes_job_and_persists_completed_state(monkeypatch, tmp_path):
    engine, factory, video_id, job_id = _setup(tmp_path)
    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)

    def process(video_to_process: int):
        assert video_to_process == video_id
        with factory() as session:
            video = session.get(Video, video_id)
            video.status = "needs_review"
            video.metadata_json = {
                "automatic_processing": {
                    "status": "completed_needs_review",
                    "progress_percent": 100,
                }
            }
            session.commit()

    try:
        assert worker.run_once("worker-test", lease_seconds=5, process_function=process)
        with factory() as session:
            job = session.get(VideoProcessingJob, job_id)
            assert job.status == "completed"
            assert job.result_json["video_id"] == video_id
            assert job.result_json["processing_status"] == "completed_needs_review"
    finally:
        engine.dispose()


def test_worker_retries_transient_pipeline_failure(monkeypatch, tmp_path):
    engine, factory, _video_id, job_id = _setup(tmp_path)
    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)

    def fail(_video_id: int):
        raise RuntimeError("temporary worker failure")

    try:
        assert worker.run_once("worker-test", lease_seconds=5, process_function=fail)
        with factory() as session:
            job = session.get(VideoProcessingJob, job_id)
            assert job.status == "retrying"
            assert job.attempts == 1
            assert job.last_error == "temporary worker failure"
            assert job.lease_owner is None
    finally:
        engine.dispose()


def test_worker_marks_missing_source_as_terminal_failure(monkeypatch, tmp_path):
    engine, factory, _video_id, job_id = _setup(tmp_path)
    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)

    def missing(_video_id: int):
        raise FileNotFoundError("original media file is missing")

    try:
        assert worker.run_once("worker-test", lease_seconds=5, process_function=missing)
        with factory() as session:
            job = session.get(VideoProcessingJob, job_id)
            assert job.status == "failed"
            assert job.attempts == 1
            assert "missing" in job.last_error
    finally:
        engine.dispose()
