import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from trading_intelligence.core.settings import get_settings

ALLOWED_VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
CHUNK_SIZE = 1024 * 1024
URI_PREFIX = "local-video://"


class VideoStorageError(ValueError):
    """Raised when a video upload violates storage policy."""


class UnsupportedVideoTypeError(VideoStorageError):
    """Raised when the uploaded filename uses an unsupported video extension."""


class VideoTooLargeError(VideoStorageError):
    """Raised when the upload exceeds the configured byte limit."""


@dataclass(frozen=True)
class StoredVideo:
    uri: str
    path: Path
    sha256: str
    size_bytes: int
    original_filename: str


class VideoStorage:
    """Store uploaded videos under a local, configured directory."""

    def __init__(self, root: Path | None = None, max_size_bytes: int | None = None):
        settings = get_settings()
        self.root = (root or Path(settings.video_storage_dir)).expanduser().resolve()
        self.max_size_bytes = (
            max_size_bytes
            if max_size_bytes is not None
            else settings.max_video_upload_mb * 1024 * 1024
        )
        if self.max_size_bytes < 1:
            raise ValueError("max_size_bytes must be positive.")

    def save_stream(self, stream: BinaryIO, filename: str | None) -> StoredVideo:
        suffix = Path(filename or "").suffix.lower()
        if suffix not in ALLOWED_VIDEO_SUFFIXES:
            raise UnsupportedVideoTypeError(
                f"Unsupported video extension. Allowed: {', '.join(sorted(ALLOWED_VIDEO_SUFFIXES))}"
            )

        self.root.mkdir(parents=True, exist_ok=True)
        stored_name = f"{uuid.uuid4().hex}{suffix}"
        destination = self.root / stored_name
        digest = hashlib.sha256()
        total_bytes = 0

        try:
            with destination.open("xb") as output:
                while chunk := stream.read(CHUNK_SIZE):
                    total_bytes += len(chunk)
                    if total_bytes > self.max_size_bytes:
                        raise VideoTooLargeError(
                            "Video exceeds the configured upload size limit."
                        )
                    digest.update(chunk)
                    output.write(chunk)
            if total_bytes == 0:
                raise VideoStorageError("Uploaded video is empty.")
        except Exception:
            destination.unlink(missing_ok=True)
            raise

        return StoredVideo(
            uri=f"{URI_PREFIX}{stored_name}",
            path=destination,
            sha256=digest.hexdigest(),
            size_bytes=total_bytes,
            original_filename=Path(filename or stored_name).name,
        )

    def resolve_uri(self, uri: str) -> Path:
        if not uri.startswith(URI_PREFIX):
            raise VideoStorageError("Video does not use the local storage URI scheme.")
        stored_name = uri.removeprefix(URI_PREFIX)
        candidate = (self.root / stored_name).resolve()
        if candidate.parent != self.root or candidate.name != stored_name:
            raise VideoStorageError("Invalid local video storage path.")
        if not candidate.is_file():
            raise FileNotFoundError("Stored video file was not found.")
        return candidate
