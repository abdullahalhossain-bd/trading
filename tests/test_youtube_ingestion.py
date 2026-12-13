import sys
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from trading_intelligence.api.main import app
from trading_intelligence.database.base import Base
from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.youtube_download_job import YouTubeDownloadJob
from trading_intelligence.database.session import get_db
from trading_intelligence.video import youtube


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


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abc%26list%3DPL123",
        "https://youtu.be/abc%2Fdef",
    ],
)
def test_canonicalize_youtube_url_rejects_unsafe_video_ids(url: str) -> None:
    with pytest.raises(ValueError, match="valid video ID"):
        youtube.canonicalize_youtube_url(url)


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


def test_import_youtube_api_queues_download_without_downloading() -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        first = client.post(
            "/api/v1/videos/from-url",
            json={"url": "https://youtu.be/abc123"},
        )
        assert first.status_code == 202
        body = first.json()
        assert body["status"] == "queued"
        assert body["download_job_id"]
        assert body["source_url"] == "https://www.youtube.com/watch?v=abc123"
        assert body["status_url"].endswith(str(body["download_job_id"]))

        second = client.post(
            "/api/v1/videos/import-youtube",
            json={"url": "https://www.youtube.com/watch?v=abc123&list=PL123"},
        )
        assert second.status_code == 202
        assert second.json()["download_job_id"] == body["download_job_id"]
        assert second.json()["queued"] is False

        status_response = client.get(body["status_url"])
        assert status_response.status_code == 200
        assert status_response.json()["status"] == "queued"

        with Session(engine) as session:
            assert len(session.scalars(select(YouTubeDownloadJob)).all()) == 1
            assert len(session.scalars(select(Video)).all()) == 0
            assert len(session.scalars(select(VideoSource)).all()) == 0
            assert len(session.scalars(select(VideoProcessingJob)).all()) == 0
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_import_youtube_api_returns_existing_video_without_new_download_job() -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(engine, expire_on_commit=False) as session:
            yield session

    with Session(engine) as session:
        source = VideoSource(
            source_type="youtube",
            source_uri="https://www.youtube.com/watch?v=abc123",
            title="Existing",
            metadata_json={},
        )
        session.add(source)
        session.flush()
        video = Video(
            source_id=source.id,
            external_id="abc123",
            title="Existing",
            status="stored",
            storage_uri="local-video://existing.mp4",
            sha256="a" * 64,
            metadata_json={},
        )
        session.add(video)
        session.commit()
        video_id = video.id

    app.dependency_overrides[get_db] = override_get_db
    try:
        response = TestClient(app).post(
            "/api/v1/videos/from-url",
            json={"url": "https://youtu.be/abc123"},
        )
        assert response.status_code == 200
        assert response.json()["status"] == "already_imported"
        assert response.json()["video_id"] == video_id
        with Session(engine) as session:
            assert len(session.scalars(select(YouTubeDownloadJob)).all()) == 0
            assert len(session.scalars(select(VideoProcessingJob)).all()) == 1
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
