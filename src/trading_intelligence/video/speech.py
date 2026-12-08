import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


class SpeechRecognitionUnavailableError(RuntimeError):
    """Raised when the optional faster-whisper package is unavailable."""


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition fails."""


SUPPORTED_MODELS = {"tiny", "base", "small", "medium", "large-v3"}
DEFAULT_CHUNK_SECONDS = 300
TRADING_TERMINOLOGY_PROMPT = (
    "Trading discussion vocabulary: XAUUSD, gold, BTCUSD, Bitcoin, USOIL, crude oil, "
    "forex, buy, sell, long, short, entry, exit, stop loss, SL, take profit, TP, "
    "break even, BE, trailing stop, risk reward, lot size, leverage, support, "
    "resistance, liquidity, order block, fair value gap, BOS, CHoCH, market structure, "
    "swing high, swing low, higher high, higher low, lower high, lower low, "
    "bullish, bearish, timeframe, M1, M5, M15, M30, H1, H4, daily."
)


def _split_audio(audio_path: Path, output_dir: Path, chunk_seconds: int) -> list[Path]:
    """Split a long WAV into short WAV files to bound Whisper feature-extraction RAM."""
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise SpeechRecognitionError(
            "ffmpeg was not found on PATH; it is required to split long audio safely."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = output_dir / "chunk_%05d.wav"
    command = [
        binary,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-map",
        "0:a:0",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-reset_timestamps",
        "1",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(pattern),
    ]
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=3600
        )
    except subprocess.TimeoutExpired as exc:
        raise SpeechRecognitionError("FFmpeg audio chunking timed out.") from exc
    if completed.returncode != 0:
        raise SpeechRecognitionError(
            completed.stderr.strip() or "FFmpeg could not split the audio."
        )
    chunks = sorted(output_dir.glob("chunk_*.wav"))
    if not chunks:
        raise SpeechRecognitionError("FFmpeg did not produce any audio chunks.")
    return chunks


def transcribe_audio(
    audio_path: Path,
    *,
    model_size: str = "base",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
) -> dict[str, Any]:
    """Transcribe audio in bounded-memory chunks and return video-relative timestamps."""
    if model_size not in SUPPORTED_MODELS:
        raise ValueError(f"model_size must be one of: {', '.join(sorted(SUPPORTED_MODELS))}")
    if not 30 <= chunk_seconds <= 900:
        raise ValueError("chunk_seconds must be between 30 and 900.")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SpeechRecognitionUnavailableError(
            'Speech dependencies are missing. Install with: pip install -e ".[speech]"'
        ) from exc

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        with tempfile.TemporaryDirectory(prefix="tip_audio_chunks_") as temporary_dir:
            chunks = _split_audio(audio_path, Path(temporary_dir), chunk_seconds)
            all_segments: list[dict[str, Any]] = []
            detected_language = language
            language_probability = 0.0
            language_observations: list[dict[str, Any]] = []

            for chunk_index, chunk_path in enumerate(chunks):
                segments_iter, info = model.transcribe(
                    str(chunk_path),
                    language=language,
                    beam_size=5,
                    vad_filter=True,
                    word_timestamps=False,
                    initial_prompt=TRADING_TERMINOLOGY_PROMPT,
                    condition_on_previous_text=False,
                )
                language_observations.append(
                    {
                        "chunk_index": chunk_index,
                        "language": info.language,
                        "language_probability": info.language_probability,
                    }
                )
                if chunk_index == 0 or detected_language is None:
                    detected_language = info.language
                    language_probability = info.language_probability
                offset_ms = chunk_index * chunk_seconds * 1000
                for segment in segments_iter:
                    all_segments.append(
                        {
                            "start_ms": max(0, offset_ms + round(segment.start * 1000)),
                            "end_ms": max(0, offset_ms + round(segment.end * 1000)),
                            "text": segment.text.strip(),
                            "chunk_index": chunk_index,
                            "language": info.language,
                            "language_probability": info.language_probability,
                            "avg_logprob": segment.avg_logprob,
                            "no_speech_prob": segment.no_speech_prob,
                        }
                    )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise SpeechRecognitionError(f"Local speech recognition failed: {exc}") from exc

    return {
        "language": detected_language or "unknown",
        "language_probability": language_probability,
        "chunk_languages": language_observations,
        "recognition_guidance": "trading_terminology_prompt_v1",
        "segments": all_segments,
    }
