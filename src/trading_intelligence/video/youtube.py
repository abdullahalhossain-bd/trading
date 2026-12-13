from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit


class YouTubeUnavailableError(RuntimeError):
    """Raised when the optional yt-dlp dependency is unavailable."""


class YouTubeDownloadError(RuntimeError):
    """Raised when a YouTube URL cannot be imported safely."""


ALLOWED_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtube-nocookie.com",
}
ALLOWED_SUFFIXES = {".mp4", ".webm", ".mkv", ".mov", ".m4v"}


def validate_youtube_url(url: str) -> str:
    """Accept only direct HTTPS YouTube video URLs; reject playlists and arbitrary hosts."""
    if not isinstance(url, str) or not url.strip() or len(url) > 2048:
        raise ValueError("A valid YouTube video URL is required.")
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("The YouTube URL contains an invalid port.") from exc
    if (
        parsed.scheme != "https"
        or host not in ALLOWED_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
    ):
        raise ValueError("Only HTTPS URLs from supported YouTube domains are accepted.")
    if host == "youtu.be" and not parsed.path.strip("/"):
        raise ValueError("The YouTube URL does not contain a video ID.")
    if (
        host != "youtu.be"
        and parsed.path.rstrip("/") != "/watch"
        and not any(parsed.path.startswith(prefix) for prefix in ("/shorts/", "/live/", "/embed/"))
    ):
        raise ValueError("Provide a YouTube watch, shorts, live, or embed video URL.")
    if parsed.path.rstrip("/") == "/watch" and not any(
        key == "v" and value for key, value in parse_qsl(parsed.query)
    ):
        raise ValueError("The YouTube watch URL is missing its video ID.")
    return url.strip()


def canonicalize_youtube_url(url: str) -> str:
    """Validate a YouTube URL and return its stable watch URL without downloading."""
    safe_url = validate_youtube_url(url)
    parsed = urlsplit(safe_url)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]
    elif parsed.path.rstrip("/") == "/watch":
        video_id = next(
            (value for key, value in parse_qsl(parsed.query) if key == "v" and value),
            "",
        )
    else:
        video_id = parsed.path.strip("/").split("/", 1)[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", video_id):
        raise ValueError("The YouTube URL does not contain a valid video ID.")
    return f"https://www.youtube.com/watch?v={video_id}"


def download_youtube_video(
    url: str,
    output_dir: Path,
    *,
    max_size_bytes: int,
) -> tuple[dict[str, Any], Path]:
    """Download one user-supplied YouTube video with yt-dlp into a controlled directory.

    This does not bypass DRM, sign-in restrictions, or private-video access controls.
    The caller is responsible for ensuring it has permission to store the video.
    """
    safe_url = validate_youtube_url(url)
    if max_size_bytes < 1:
        raise ValueError("max_size_bytes must be positive.")
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise YouTubeUnavailableError(
            'YouTube import requires yt-dlp. Install with: pip install -e ".[youtube]"'
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    options = {
        "format": "bestvideo*+bestaudio/best",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": False,
        "socket_timeout": 30,
        "retries": 2,
        "fragment_retries": 2,
        "max_filesize": max_size_bytes,
        "restrictfilenames": True,
    }
    try:
        with YoutubeDL(options) as downloader:
            info = downloader.extract_info(safe_url, download=False)
            if not isinstance(info, dict) or info.get("_type") == "playlist":
                raise YouTubeDownloadError(
                    "A single YouTube video is required; playlists are disabled."
                )
            if info.get("is_live") is True or info.get("live_status") == "is_live":
                raise YouTubeDownloadError(
                    "The YouTube stream is currently live. Real-time stream capture is not "
                    "supported; import the replay after the stream ends."
                )
            if info.get("is_upcoming") is True or info.get("live_status") == "is_upcoming":
                raise YouTubeDownloadError(
                    "The YouTube stream has not started yet; try again after it ends."
                )
            info = downloader.process_ie_result(info, download=True)
    except YouTubeDownloadError:
        raise
    except Exception as exc:
        raise YouTubeDownloadError(f"YouTube download failed: {exc}") from exc

    if not isinstance(info, dict):
        raise YouTubeDownloadError("yt-dlp did not return video metadata.")

    candidates = [
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES
    ]
    if len(candidates) != 1:
        raise YouTubeDownloadError("yt-dlp did not produce exactly one supported video file.")
    video_path = candidates[0]
    if video_path.stat().st_size <= 0:
        raise YouTubeDownloadError("The downloaded video file is empty.")
    if video_path.stat().st_size > max_size_bytes:
        video_path.unlink(missing_ok=True)
        raise YouTubeDownloadError("The downloaded video exceeds the configured size limit.")

    duration = info.get("duration")
    duration_ms = (
        round(float(duration) * 1000)
        if isinstance(duration, (int, float)) and duration >= 0
        else None
    )
    metadata = {
        "youtube_id": str(info.get("id") or video_path.stem),
        "title": str(info.get("title") or video_path.stem)[:512],
        "duration_ms": duration_ms,
        "webpage_url": str(info.get("webpage_url") or safe_url),
        "channel": str(info.get("channel") or info.get("uploader") or "")[:256] or None,
        "upload_date": str(info.get("upload_date") or "") or None,
        "description": str(info.get("description") or "")[:4000],
        "extractor": str(info.get("extractor_key") or "YoutubeDL"),
        "source": "youtube",
    }
    return metadata, video_path
