import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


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
        duration_ms = round(float(format_data["duration"]) * 1000)
    except (KeyError, TypeError, ValueError):
        duration_ms = None

    raw_size = str(format_data.get("size", ""))
    return {
        "duration_ms": duration_ms,
        "format_name": format_data.get("format_name"),
        "size_bytes": int(raw_size) if raw_size.isdigit() else None,
        "streams": metadata.get("streams", []),
    }


def extract_frames(
    video_path: Path,
    output_dir: Path,
    *,
    fps: float = 0.2,
    max_frames: int = 500,
    timeout_seconds: int = 600,
) -> list[Path]:
    """Extract timestamp-ordered JPEG frames at a bounded sampling rate."""
    if not 0.01 <= fps <= 2.0:
        raise ValueError("fps must be between 0.01 and 2.0.")
    if not 1 <= max_frames <= 5000:
        raise ValueError("max_frames must be between 1 and 5000.")

    binary = _require_binary("ffmpeg")
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_frame in output_dir.glob("frame_*.jpg"):
        stale_frame.unlink()

    pattern = output_dir / "frame_%06d.jpg"
    command = [
        binary,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        f"fps={fps:.4f}",
        "-frames:v",
        str(max_frames),
        "-q:v",
        "2",
        "-y",
        str(pattern),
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
        raise MediaProcessingError("FFmpeg frame extraction timed out.") from exc

    if result.returncode != 0:
        raise MediaProcessingError(result.stderr.strip() or "FFmpeg frame extraction failed.")
    return sorted(output_dir.glob("frame_*.jpg"))
