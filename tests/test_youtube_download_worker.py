from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from trading_intelligence.database import models as _models  # noqa: F401
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.youtube_download_job import YouTubeDownloadJob
from trading_intelligence.video import youtube_download_worker as worker
from trading_intelligence.video.storage import VideoStorage
from trading_intelligence.video.youtube_download_queue import enqueue_youtube_download


def _setup(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'youtube-worker.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        job, _ = enqueue_youtube_download(
            session, "https://www.youtube.com/watch?v=abc123"
        )
        session.commit()
        job_id = job.id
    return engine, factory, job_id


def test_youtube_worker_downloads_validates_stores_and_queues_pipeline(monkeypatch, tmp_path):
    engine, factory, download_job_id = _setup(tmp_path)
    storage = VideoStorage(
        root=tmp_path / "stored",
        max_size_bytes=1024,
        min_free_space_bytes=0,
    )
    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)
    monkeypatch.setattr(worker, "VideoStorage", lambda: storage)
    monkeypatch.setattr(
        worker,
        "validate_video_file",
        lambda _path: {
            "duration_ms": 60_000,
            "format_name": "mov,mp4",
            "size_bytes": 12,
            "streams": [{"codec_type": "video", "codec_name": "h264"}],
            "video": {"codec": "h264", "width": 1280, "height": 720, "fps": 30.0},
            "audio": [],
            "has_audio": False,
            "validated": True,
        },
    )

    def fake_download(url: str, output_dir: Path, *, max_size_bytes: int):
        assert url == "https://www.youtube.com/watch?v=abc123"
        assert max_size_bytes == 1024
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "abc123.mp4"
        path.write_bytes(b"fake-video-data")
        return (
            {
                "youtube_id": "abc123",
                "title": "Gold trading lesson",
                "duration_ms": 60_000,
                "source": "youtube",
            },
            path,
        )

    try:
        assert worker.run_once(
            "youtube-worker-test",
            lease_seconds=30,
            download_function=fake_download,
        )
        with factory() as session:
            download_job = session.get(YouTubeDownloadJob, download_job_id)
            assert download_job.status == "completed"
            assert download_job.video_id is not None
            video = session.get(Video, download_job.video_id)
            assert video.status == "stored"
            assert video.sha256
            assert storage.resolve_uri(video.storage_uri).read_bytes() == b"fake-video-data"
            source = session.get(VideoSource, video.source_id)
            assert source.source_uri == "https://www.youtube.com/watch?v=abc123"
            processing_jobs = list(session.scalars(select(VideoProcessingJob)).all())
            assert len(processing_jobs) == 1
            assert processing_jobs[0].status == "queued"
            assert download_job.result_json["processing_job_id"] == processing_jobs[0].id
    finally:
        engine.dispose()


def test_youtube_worker_retries_transient_download_failure(monkeypatch, tmp_path):
    engine, factory, download_job_id = _setup(tmp_path)
    monkeypatch.setattr(worker, "get_session_factory", lambda: factory)
    monkeypatch.setattr(
        worker,
        "VideoStorage",
        lambda: VideoStorage(
            root=tmp_path / "failed-storage",
            max_size_bytes=1024,
            min_free_space_bytes=0,
        ),
    )

    def fail(_url: str, _output_dir: Path, *, max_size_bytes: int):
        raise RuntimeError("temporary network interruption")

    try:
        assert worker.run_once(
            "youtube-worker-test",
            lease_seconds=30,
            download_function=fail,
        )
        with factory() as session:
            job = session.get(YouTubeDownloadJob, download_job_id)
            assert job.status == "retrying"
            assert job.attempts == 1
            assert "network interruption" in job.last_error
            assert job.lease_owner is None
    finally:
        engine.dispose()
