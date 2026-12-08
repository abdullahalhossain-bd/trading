from pathlib import Path
from typing import Any


class SpeechRecognitionUnavailableError(RuntimeError):
    """Raised when the optional faster-whisper package is unavailable."""


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition fails."""


SUPPORTED_MODELS = {"tiny", "base", "small", "medium", "large-v3"}


def transcribe_audio(
    audio_path: Path,
    *,
    model_size: str = "base",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
) -> dict[str, Any]:
    """Run local multilingual Whisper inference and return timestamped segments."""
    if model_size not in SUPPORTED_MODELS:
        raise ValueError(f"model_size must be one of: {', '.join(sorted(SUPPORTED_MODELS))}")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SpeechRecognitionUnavailableError(
            'Speech dependencies are missing. Install with: pip install -e ".[speech]"'
        ) from exc

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        segments_iter, info = model.transcribe(
            str(audio_path),
            language=language,
            beam_size=5,
            vad_filter=True,
            word_timestamps=False,
        )
        segments = [
            {
                "start_ms": max(0, round(segment.start * 1000)),
                "end_ms": max(0, round(segment.end * 1000)),
                "text": segment.text.strip(),
                "avg_logprob": segment.avg_logprob,
                "no_speech_prob": segment.no_speech_prob,
            }
            for segment in segments_iter
        ]
    except (OSError, RuntimeError, ValueError) as exc:
        raise SpeechRecognitionError(f"Local speech recognition failed: {exc}") from exc

    return {
        "language": info.language,
        "language_probability": info.language_probability,
        "segments": segments,
    }
