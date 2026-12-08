import shutil
import subprocess
from pathlib import Path


class AudioProcessingError(RuntimeError):
    """Raised when FFmpeg cannot extract usable audio."""


def extract_audio(
    video_path: Path,
    output_path: Path,
    *,
    timeout_seconds: int = 3600,
) -> Path:
    """Extract the first audio stream as mono 16 kHz PCM WAV."""
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise AudioProcessingError(
            "ffmpeg was not found on PATH. Install FFmpeg and restart the terminal."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        binary,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(output_path),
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
        raise AudioProcessingError("FFmpeg audio extraction timed out.") from exc

    if result.returncode != 0:
        output_path.unlink(missing_ok=True)
        message = result.stderr.strip() or "FFmpeg audio extraction failed."
        raise AudioProcessingError(message)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise AudioProcessingError("FFmpeg produced an empty audio file.")
    return output_path
