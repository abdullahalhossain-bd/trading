from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import types

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import routes as api_routes
from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.audit_log import AuditLog
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.session import get_db
from trading_intelligence.video.ffmpeg import FFmpegUnavailableError, MediaProcessingError
from trading_intelligence.video.storage import VideoStorage


def _valid_probe() -> dict:
    return {
        "duration_ms": 60_000,
        "format_name": "mov,mp4",
        "size_bytes": 12,
        "streams": [{"codec_type": "video", "codec_name": "h264"}],
        "container_format": "mov,mp4",
        "video": {
            "codec": "h264",
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "avg_frame_rate": "30/1",
            "r_frame_rate": "30/1",
        },
        "audio": [{"codec": "aac", "sample_rate": "48000", "channels": 2}],
        "has_audio": True,
        "validated": True,
    }


@pytest.fixture
def upload_api(monkeypatch, tmp_path):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(
        api_routes,
        "VideoStorage",
        lambda: VideoStorage(root=tmp_path, max_size_bytes=1024),
    )
    monkeypatch.setattr(api_routes, "validate_video_file", lambda _path: _valid_probe())
    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestClient(app), engine, tmp_path
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


@pytest.mark.parametrize("suffix", [".mp4", ".mkv", ".mov"])
def test_video_upload_api_persists_file_checksum_and_media_metadata(upload_api, suffix):
    client, engine, storage_root = upload_api
    payload = b"sample video bytes"
    response = client.post(
        "/api/v1/videos/upload",
        files={"file": (f"gold-session{suffix}", payload, "application/octet-stream")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["sha256"] == sha256(payload).hexdigest()
    assert body["status"] == "stored"
    assert body["duration_ms"] == 60_000
    assert body["metadata_json"]["ingestion"]["media_validation"] == "passed"
    assert body["metadata_json"]["media_probe"]["video"]["fps"] == 30.0

    stored_path = storage_root / body["storage_uri"].removeprefix("local-video://")
    assert stored_path.read_bytes() == payload
    with Session(engine) as session:
        video = session.get(Video, body["id"])
        assert video is not None
        assert len(session.scalars(select(VideoSource)).all()) == 1
        jobs = list(session.scalars(select(VideoProcessingJob)).all())
        assert len(jobs) == 1
        assert jobs[0].video_id == body["id"]
        assert jobs[0].status == "queued"
        assert body["metadata_json"]["processing_job_id"] == jobs[0].id
        assert len(session.scalars(select(AuditLog)).all()) == 1


def test_video_upload_api_rejects_corrupt_media_and_removes_temp_file(upload_api, monkeypatch):
    client, engine, storage_root = upload_api

    def reject_media(_path: Path) -> dict:
        raise MediaProcessingError("ffprobe could not read the video.")

    monkeypatch.setattr(api_routes, "validate_video_file", reject_media)
    response = client.post(
        "/api/v1/videos/upload",
        files={"file": ("corrupt.mp4", b"not-a-video", "video/mp4")},
    )

    assert response.status_code == 422
    assert list(storage_root.iterdir()) == []
    with Session(engine) as session:
        assert session.scalars(select(Video)).all() == []
        assert session.scalars(select(VideoSource)).all() == []


def test_video_upload_api_rejects_unsupported_extension(upload_api):
    client, engine, storage_root = upload_api
    response = client.post(
        "/api/v1/videos/upload",
        files={"file": ("payload.exe", b"not-a-video", "application/octet-stream")},
    )

    assert response.status_code == 415
    assert list(storage_root.iterdir()) == []
    with Session(engine) as session:
        assert session.scalars(select(Video)).all() == []


def test_video_upload_api_returns_payload_too_large(upload_api):
    client, engine, storage_root = upload_api
    response = client.post(
        "/api/v1/videos/upload",
        files={"file": ("large.mp4", b"x" * 2048, "video/mp4")},
    )

    assert response.status_code == 413
    assert list(storage_root.iterdir()) == []
    with Session(engine) as session:
        assert session.scalars(select(Video)).all() == []


def test_video_upload_api_returns_service_unavailable_without_ffprobe(upload_api, monkeypatch):
    client, engine, storage_root = upload_api

    def missing_ffprobe(_path: Path) -> dict:
        raise FFmpegUnavailableError("ffprobe is not installed.")

    monkeypatch.setattr(api_routes, "validate_video_file", missing_ffprobe)
    response = client.post(
        "/api/v1/videos/upload",
        files={"file": ("chart.mp4", b"valid-media", "video/mp4")},
    )

    assert response.status_code == 503
    assert list(storage_root.iterdir()) == []
    with Session(engine) as session:
        assert session.scalars(select(Video)).all() == []
        assert session.scalars(select(VideoSource)).all() == []


def test_video_upload_api_returns_insufficient_storage(upload_api, monkeypatch):
    client, engine, storage_root = upload_api
    guarded_storage = VideoStorage(
        root=storage_root,
        max_size_bytes=1024,
        min_free_space_bytes=10**15,
    )
    monkeypatch.setattr(api_routes, "VideoStorage", lambda: guarded_storage)
    response = client.post(
        "/api/v1/videos/upload",
        files={"file": ("chart.mp4", b"valid-media", "video/mp4")},
    )

    assert response.status_code == 507
    assert list(storage_root.iterdir()) == []
    with Session(engine) as session:
        assert session.scalars(select(Video)).all() == []


def test_identical_uploads_reuse_existing_video_and_processing_job(upload_api):
    client, engine, storage_root = upload_api
    payload = b"same-video-content"
    first = client.post(
        "/api/v1/videos/upload",
        files={"file": ("first.mp4", payload, "video/mp4")},
    )
    second = client.post(
        "/api/v1/videos/upload",
        files={"file": ("renamed-copy.mov", payload, "video/quicktime")},
    )

    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["metadata_json"]["duplicate_upload_deduplicated"] is True
    assert len(list(storage_root.iterdir())) == 1

    with Session(engine) as session:
        assert len(session.scalars(select(Video)).all()) == 1
        assert len(session.scalars(select(VideoSource)).all()) == 1
        jobs = list(session.scalars(select(VideoProcessingJob)).all())
        assert len(jobs) == 1
        assert jobs[0].id == first.json()["metadata_json"]["processing_job_id"]
        assert len(session.scalars(select(AuditLog)).all()) == 2


def test_concurrent_identical_uploads_create_only_one_video_and_job(monkeypatch, tmp_path):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'concurrent-upload.db').as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 15},
    )
    Base.metadata.create_all(engine)
    storage_root = tmp_path / "media"
    storage = VideoStorage(
        root=storage_root,
        max_size_bytes=1024,
        min_free_space_bytes=0,
    )

    def override_get_db() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    monkeypatch.setattr(api_routes, "VideoStorage", lambda: storage)
    monkeypatch.setattr(api_routes, "validate_video_file", lambda _path: _valid_probe())
    app.dependency_overrides[get_db] = override_get_db
    payload = b"concurrent-same-content"
    try:
        with TestClient(app) as client:

            def upload(filename: str):
                return client.post(
                    "/api/v1/videos/upload",
                    files={"file": (filename, payload, "video/mp4")},
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                responses = list(pool.map(upload, ["parallel-a.mp4", "parallel-b.mp4"]))

        assert sorted(response.status_code for response in responses) == [200, 201]
        assert len({response.json()["id"] for response in responses}) == 1
        with Session(engine) as session:
            assert len(session.scalars(select(Video)).all()) == 1
            assert len(session.scalars(select(VideoSource)).all()) == 1
            assert len(session.scalars(select(VideoProcessingJob)).all()) == 1
        assert len(list(storage_root.iterdir())) == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()



def test_video_url_ingestion_rejects_non_youtube_hosts(upload_api):
    client, engine, storage_root = upload_api
    response = client.post(
        "/api/v1/videos/from-url",
        json={"url": "https://example.com/video.mp4"},
    )

    assert response.status_code == 422
    assert list(storage_root.iterdir()) == []
    with Session(engine) as session:
        assert session.scalars(select(Video)).all() == []
        assert session.scalars(select(VideoProcessingJob)).all() == []


def test_video_url_ingestion_downloads_then_queues_full_pipeline(upload_api, monkeypatch):
    client, engine, _storage_root = upload_api

    class FakeYoutubeDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, download):
            assert download is True
            Path(self.options["outtmpl"].replace("%(ext)s", "mp4")).write_bytes(
                b"downloaded-video"
            )
            return {"title": "Trading lesson"}

    fake_module = types.ModuleType("yt_dlp")
    fake_module.YoutubeDL = FakeYoutubeDL
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_module)

    response = client.post(
        "/api/v1/videos/from-url",
        json={"url": "https://www.youtube.com/watch?v=abcdefghijk"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["title"].startswith("Trading lesson")
    assert body["status"] == "stored"
    with Session(engine) as session:
        assert len(session.scalars(select(Video)).all()) == 1
        jobs = list(session.scalars(select(VideoProcessingJob)).all())
        assert len(jobs) == 1
        assert jobs[0].status == "queued"
