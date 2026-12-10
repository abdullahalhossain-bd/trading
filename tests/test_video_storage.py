import hashlib
from collections import namedtuple
from io import BytesIO

import pytest

from trading_intelligence.video.storage import (
    InsufficientStorageError,
    VideoStorage,
    VideoStorageError,
)


def test_video_storage_writes_checksum_and_safe_uri(tmp_path) -> None:
    payload = b"local video bytes"
    storage = VideoStorage(root=tmp_path, max_size_bytes=1024)

    stored = storage.save_stream(BytesIO(payload), "gold-session.MP4")

    assert stored.sha256 == hashlib.sha256(payload).hexdigest()
    assert stored.size_bytes == len(payload)
    assert stored.uri.startswith("local-video://")
    assert storage.resolve_uri(stored.uri).read_bytes() == payload
    assert stored.path.parent == tmp_path


def test_video_storage_rejects_unknown_extension(tmp_path) -> None:
    storage = VideoStorage(root=tmp_path, max_size_bytes=1024)

    with pytest.raises(VideoStorageError):
        storage.save_stream(BytesIO(b"data"), "not-a-video.exe")


def test_video_storage_removes_partial_file_after_size_limit(tmp_path) -> None:
    storage = VideoStorage(root=tmp_path, max_size_bytes=3)

    with pytest.raises(VideoStorageError):
        storage.save_stream(BytesIO(b"too large"), "large.mp4")

    assert list(tmp_path.iterdir()) == []


def test_video_storage_rejects_path_traversal_uri(tmp_path) -> None:
    storage = VideoStorage(root=tmp_path, max_size_bytes=1024)

    with pytest.raises(VideoStorageError):
        storage.resolve_uri("local-video://../secret.mp4")


def test_video_storage_rejects_upload_when_free_disk_reserve_is_low(
    monkeypatch, tmp_path
):
    DiskUsage = namedtuple("DiskUsage", "total used free")
    monkeypatch.setattr(
        "trading_intelligence.video.storage.shutil.disk_usage",
        lambda _path: DiskUsage(100, 80, 20),
    )
    storage = VideoStorage(
        root=tmp_path,
        max_size_bytes=1024,
        min_free_space_bytes=50,
    )

    with pytest.raises(InsufficientStorageError):
        storage.save_stream(BytesIO(b"payload"), "low-disk.mp4")

    assert list(tmp_path.iterdir()) == []


def test_video_storage_cleans_partial_file_if_disk_reserve_drops_mid_upload(
    monkeypatch, tmp_path
):
    DiskUsage = namedtuple("DiskUsage", "total used free")
    readings = iter([DiskUsage(1000, 100, 900), DiskUsage(1000, 960, 40)])
    monkeypatch.setattr(
        "trading_intelligence.video.storage.shutil.disk_usage",
        lambda _path: next(readings),
    )
    storage = VideoStorage(
        root=tmp_path,
        max_size_bytes=1024,
        min_free_space_bytes=50,
    )

    with pytest.raises(InsufficientStorageError):
        storage.save_stream(BytesIO(b"payload"), "mid-upload.mp4")

    assert list(tmp_path.iterdir()) == []


def test_video_storage_detects_source_checksum_mismatch(tmp_path):
    payload = b"immutable-original"
    storage = VideoStorage(
        root=tmp_path,
        max_size_bytes=1024,
        min_free_space_bytes=0,
    )
    stored = storage.save_stream(BytesIO(payload), "source.mov")

    assert storage.verify_integrity(stored.uri, stored.sha256) is True
    stored.path.write_bytes(b"modified-source")
    assert storage.verify_integrity(stored.uri, stored.sha256) is False
