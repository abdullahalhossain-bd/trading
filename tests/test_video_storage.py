import hashlib
from io import BytesIO

import pytest

from trading_intelligence.video.storage import VideoStorage, VideoStorageError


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
