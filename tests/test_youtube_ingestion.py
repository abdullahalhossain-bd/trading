import sys
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api import youtube_routes
from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.audit_log import AuditLog
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.session import get_db
from trading_intelligence.video import youtube
from trading_intelligence.video.storage import VideoStorage


@pytest.mark.parametrize(
    "url",
    [
        "http://www.youtube.com/watch?v=abc123",
        "https://example.com/watch?v=abc123",
        "https://www.youtube.com/",
        "https://www.youtube.com/watch",
        "https://user@www.youtube.com/watch?v=abc123",
        "https://www.youtube.com:8443/watch?v=abc123",
    ],
)
def test_validate_youtube_url_rejects_unsafe_or_incomplete_urls(url: str) -> None:
    with pytest.raises(ValueError):
        youtube.validate_youtube_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abc123",
        "https://youtu.be/abc123",
        "https://www.youtube.com/shorts/abc123",
        "https://www.youtube.com/live/abc123",
    ],
)
def test_validate_youtube_url_accepts_supported_video_urls(url: str) -> None:
    assert youtube.validate_youtube_url(url) == url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://youtu.be/abc123", "https://www.youtube.com/watch?v=abc123"),
        (
            "https://www.youtube.com/watch?v=abc123&list=PL123",
            "https://www.youtube.com/watch?v=abc123",
        ),
        ("https://www.youtube.com/shorts/abc123", "https://www.youtube.com/watch?v=abc123"),
        ("https://www.youtube.com/live/abc123", "https://www.youtube.com/watch?v=abc123"),
        ("https://www.youtube.com/embed/abc123", "https://www.youtube.com/watch?v=abc123"),
    ],
)
def test_canonicalize_youtube_url(url: str, expected: str) -> None:
    assert youtube.canonicalize_youtube_url(url) == expected


def test_download_youtube_video_uses_single_video_and_size_limit(monkeypatch, tmp_path) -> None:
    class FakeYoutubeDL:
        def __init__(self, options):
            assert options["noplaylist"] is True
            assert options["max_filesize"] == 1024
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, download):
            assert download is False
            return {
                "id": "abc123",
                "title": "Gold market lesson",
                "duration": 120,
                "webpage_url": "https://www.youtube.com/watch?v=abc123",
                "channel": "Trading educator",
                "upload_date": "20260101",
                "extractor_key": "Youtube",
            }

        def process_ie_result(self, info, download):
            assert download is True
            output = tmp_path / "downloads" / "abc123.mp4"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"video-bytes")
            return info

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    metadata, path = youtube.download_youtube_video(
        "https://youtu.be/abc123",
        tmp_path / "downloads",
        max_size_bytes=1024,
    )
    assert path.read_bytes() == b"video-bytes"
    assert metadata["youtube_id"] == "abc123"
    assert metadata["duration_ms"] == 120_000
    assert metadata["channel"] == "Trading educator"


def test_download_youtube_video_rejects_playlist_result(monkeypatch, tmp_path) -> None:
    class FakeYoutubeDL:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, download):
            return {"_type": "playlist", "entries": []}

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    with pytest.raises(youtube.YouTubeDownloadError, match="single YouTube video"):
        youtube.download_youtube_video(
            "https://youtu.be/abc123",
            tmp_path,
            max_size_bytes=1024,
        )


def test_import_youtube_api_persists_video_and_is_idempotent(monkeypatch, tmp_path) -> None:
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
        youtube_routes, "VideoStorage", lambda: VideoStorage(root=tmp_path, max_size_bytes=1024)
    )

    download_calls = 0

    def fake_download(_url: str, output_dir: Path, *, max_size_bytes: int):
        nonlocal download_calls
        download_calls += 1
        assert max_size_bytes == 1024
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "abc123.mp4"
        path.write_bytes(b"youtube-video")
        return (
            {
                "youtube_id": "abc123",
                "title": "Historical gold lesson",
                "duration_ms": 60_000,
                "webpage_url": "https://www.youtube.com/watch?v=abc123",
                "channel": "Trading educator",
                "source": "youtube",
            },
            path,
        )

    monkeypatch.setattr(youtube_routes, "download_youtube_video", fake_download)
    monkeypatch.setattr(
        youtube_routes,
        "validate_video_file",
        lambda _path: {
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
            "audio": [],
            "has_audio": False,
            "validated": True,
        },
    )
    app.dependency_overrides[get_db] = override_get_db

    try:
        client = TestClient(app)
        first = client.post(
            "/api/v1/videos/import-youtube",
            json={"url": "https://youtu.be/abc123"},
        )
        assert first.status_code == 201
        body = first.json()
        assert body["status"] == "stored_processing_queued"
        assert body["job_id"]
        assert body["job_status"] == "queued"
        assert body["video"]["source_uri"] == "https://www.youtube.com/watch?v=abc123"
        assert body["video"]["sha256"]
        stored_path = tmp_path / body["video"]["storage_uri"].removeprefix("local-video://")
        assert stored_path.read_bytes() == b"youtube-video"

        second = client.post(
            "/api/v1/videos/import-youtube",
            json={"url": "https://youtu.be/abc123"},
        )
        assert second.status_code == 200
        assert second.json()["status"] == "already_imported"
        assert second.json()["job_id"] == body["job_id"]
        assert download_calls == 1

        with Session(engine) as session:
            assert len(session.scalars(select(Video)).all()) == 1
            assert len(session.scalars(select(VideoSource)).all()) == 1
            jobs = list(session.scalars(select(VideoProcessingJob)).all())
            assert len(jobs) == 1
            assert jobs[0].id == body["job_id"]
            assert jobs[0].status == "queued"
            audit_rows = list(session.scalars(select(AuditLog)).all())
            assert len(audit_rows) == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_download_youtube_video_rejects_active_live_stream(monkeypatch, tmp_path) -> None:
    class FakeYoutubeDL:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def extract_info(self, _url, download):
            assert download is False
            return {"id": "abc123", "is_live": True, "live_status": "is_live"}

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    with pytest.raises(youtube.YouTubeDownloadError, match="currently live"):
        youtube.download_youtube_video(
            "https://www.youtube.com/live/abc123",
            tmp_path,
            max_size_bytes=1024,
        )
