import json
import logging
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from trading_intelligence.core.settings import get_settings
from trading_intelligence.video.storage import InsufficientStorageError

logger = logging.getLogger(__name__)


class FFmpegUnavailableError(RuntimeError):
    """Raised when FFmpeg command-line tools are not installed."""


class MediaProcessingError(RuntimeError):
    """Raised when FFmpeg cannot process the supplied media."""


def _require_binary(name: str) -> str:
    binary = shutil.which(name)
    if binary is None:
        raise FFmpegUnavailableError(
            f"{name} was not found on PATH. Install a free FFmpeg build and restart the terminal."
        )
    return binary


def probe_video(video_path: Path, timeout_seconds: int = 30) -> dict[str, Any]:
    """Read container/stream metadata using ffprobe; never invokes a shell."""
    binary = _require_binary("ffprobe")
    command = [
        binary,
        "-v",
        "error",
        "-show_entries",
        (
            "format=duration,format_name,size:"
            "stream=codec_type,codec_name,width,height,r_frame_rate,"
            "avg_frame_rate,sample_rate,channels"
        ),
        "-of",
        "json",
        str(video_path),
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError("ffprobe timed out while reading the video.") from exc

    if result.returncode != 0:
        raise MediaProcessingError(result.stderr.strip() or "ffprobe could not read the video.")
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProcessingError("ffprobe returned invalid JSON metadata.") from exc

    format_data = metadata.get("format", {})
    try:
        duration_seconds = float(format_data["duration"])
        duration_ms = (
            round(duration_seconds * 1000)
            if math.isfinite(duration_seconds) and duration_seconds > 0
            else None
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        duration_ms = None

    raw_size = str(format_data.get("size", ""))
    return {
        "duration_ms": duration_ms,
        "format_name": format_data.get("format_name"),
        "size_bytes": int(raw_size) if raw_size.isdigit() else None,
        "streams": metadata.get("streams", []),
    }


def _contiguous_frame_count(output_dir: Path) -> int:
    """Return the number of sequential frames beginning at frame 000001."""
    existing = {
        int(path.stem.removeprefix("frame_"))
        for path in output_dir.glob("frame_*.jpg")
        if path.stem.removeprefix("frame_").isdigit()
    }
    count = 0
    while count + 1 in existing:
        candidate = output_dir / f"frame_{count + 1:06d}.jpg"
        try:
            with candidate.open("rb") as image_file:
                valid_jpeg = image_file.read(2) == b"\xff\xd8"
                image_file.seek(-2, 2)
                valid_jpeg = valid_jpeg and image_file.read(2) == b"\xff\xd9"
        except (OSError, ValueError):
            valid_jpeg = False
        if not valid_jpeg:
            break
        count += 1
    for index in existing:
        if index > count:
            (output_dir / f"frame_{index:06d}.jpg").unlink(missing_ok=True)
    return count


def extract_frames(
    video_path: Path,
    output_dir: Path,
    *,
    fps: float = 0.2,
    max_frames: int = 500,
    timeout_seconds: int | None = None,
    chunk_frames: int = 300,
    threads: int | None = None,
) -> list[Path]:
    """Extract frames in bounded, resumable chunks without deleting completed frames.

    Each FFmpeg invocation handles at most chunk_frames images. Completed chunks are
    moved into the final numbered sequence. A later call resumes after the last
    contiguous frame if a subsequent chunk times out.
    """
    if not 0.01 <= fps <= 2.0:
        raise ValueError("fps must be between 0.01 and 2.0.")
    if not 1 <= max_frames <= 5000:
        raise ValueError("max_frames must be between 1 and 5000.")
    if timeout_seconds is not None and timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive.")
    if not 1 <= chunk_frames <= 1000:
        raise ValueError("chunk_frames must be between 1 and 1000.")

    settings = get_settings()
    timeout = settings.video_ffmpeg_timeout_seconds if timeout_seconds is None else timeout_seconds
    thread_count = settings.video_ffmpeg_threads if threads is None else threads
    if timeout < 1:
        raise ValueError("timeout_seconds must be positive.")
    if thread_count < 1 or thread_count > 16:
        raise ValueError("threads must be between 1 and 16.")

    binary = _require_binary("ffmpeg")
    output_dir.mkdir(parents=True, exist_ok=True)
    completed = min(_contiguous_frame_count(output_dir), max_frames)

    while completed < max_frames:
        free_bytes = shutil.disk_usage(output_dir).free
        minimum_free_bytes = settings.video_min_free_disk_mb * 1024 * 1024
        if free_bytes < minimum_free_bytes:
            raise InsufficientStorageError(
                "FFmpeg frame extraction reached the configured disk safety reserve."
            )
        requested = min(chunk_frames, max_frames - completed)
        start_seconds = completed / fps
        with tempfile.TemporaryDirectory(prefix=".ffmpeg_chunk_", dir=output_dir) as temp:
            temp_dir = Path(temp)
            pattern = temp_dir / "chunk_%06d.jpg"
            command = [
                binary,
                "-nostdin",
                "-v",
                "error",
                "-ss",
                f"{start_seconds:.6f}",
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-vf",
                f"fps={fps:.8f}",
                "-frames:v",
                str(requested),
                "-q:v",
                "2",
                "-threads",
                str(thread_count),
                "-y",
                str(pattern),
            ]
            try:
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise MediaProcessingError(
                    f"FFmpeg frame extraction timed out in chunk after {completed} frames; "
                    "completed frames were preserved and the next run can resume."
                ) from exc

            if result.returncode != 0:
                raise MediaProcessingError(
                    result.stderr.strip() or "FFmpeg frame extraction failed."
                )

            chunk_paths = sorted(temp_dir.glob("chunk_*.jpg"))
            if not chunk_paths:
                break
            for offset, chunk_path in enumerate(chunk_paths, start=1):
                destination = output_dir / f"frame_{completed + offset:06d}.jpg"
                shutil.move(str(chunk_path), str(destination))
            completed += len(chunk_paths)
            logger.info(
                "FFmpeg extraction progress: %s/%s frames (%.1f%%)",
                completed,
                max_frames,
                100 * completed / max_frames,
            )
            if len(chunk_paths) < requested:
                break

    return sorted(output_dir.glob("frame_*.jpg"))[:max_frames]


def probe_frame_pts(video_path: Path, timeout_seconds: int | None = None) -> list[float]:
    """Decode source video timestamps in presentation order using ffprobe best-effort PTS."""
    from trading_intelligence.video.frame_timeline import parse_ffprobe_frame_pts

    settings = get_settings()
    timeout = settings.video_ffmpeg_timeout_seconds if timeout_seconds is None else timeout_seconds
    if timeout < 1:
        raise ValueError("timeout_seconds must be positive.")
    binary = _require_binary("ffprobe")
    command = [
        binary,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp_time",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError(
            "ffprobe timed out while reading source frame timestamps."
        ) from exc
    if result.returncode != 0:
        raise MediaProcessingError(
            result.stderr.strip() or "ffprobe could not read source frame timestamps."
        )
    try:
        return parse_ffprobe_frame_pts(result.stdout)
    except ValueError as exc:
        raise MediaProcessingError(str(exc)) from exc
