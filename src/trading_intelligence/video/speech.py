import hashlib
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


class SpeechRecognitionUnavailableError(RuntimeError):
    """Raised when the optional faster-whisper package is unavailable."""


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition fails."""


SUPPORTED_MODELS = {"tiny", "base", "small", "medium", "large-v3"}
DEFAULT_CHUNK_SECONDS = 120
TRADING_TERMINOLOGY_PROMPT = (
    "Trading discussion vocabulary: XAUUSD, gold, BTCUSD, Bitcoin, USOIL, crude oil, "
    "forex, buy, sell, long, short, entry, exit, stop loss, SL, take profit, TP, "
    "break even, BE, trailing stop, risk reward, lot size, leverage, support, "
    "resistance, liquidity, order block, fair value gap, BOS, CHoCH, market structure, "
    "swing high, swing low, higher high, higher low, lower high, lower low, "
    "bullish, bearish, timeframe, M1, M5, M15, M30, H1, H4, daily."
)


def _split_audio(audio_path: Path, output_dir: Path, chunk_seconds: int) -> list[Path]:
    """Split long audio into bounded-memory WAV chunks for parallel ASR."""
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise SpeechRecognitionError(
            "ffmpeg was not found on PATH; it is required to split long audio safely."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = output_dir / "chunk_%05d.wav"
    command = [
        binary, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(audio_path), "-map", "0:a:0", "-f", "segment",
        "-segment_time", str(chunk_seconds), "-reset_timestamps", "1",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-y", str(pattern),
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


def _audio_fingerprint(audio_path: Path) -> str:
    """Hash source audio so checkpoints cannot be reused for different media."""
    digest = hashlib.sha256()
    with audio_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_chunk_checkpoint(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        return None
    language = data.get("language")
    probability = data.get("language_probability")
    if not isinstance(language, str) or not isinstance(probability, (int, float)):
        return None
    if not all(isinstance(segment, dict) for segment in data["segments"]):
        return None
    return data


def _write_chunk_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_path.replace(path)


def transcribe_audio(
    audio_path: Path,
    *,
    model_size: str = "base",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    checkpoint_dir: Path | None = None,
    beam_size: int = 1,
    cpu_threads: int = 6,
    workers: int = 1,
) -> dict[str, Any]:
    """Transcribe independent chunks concurrently and checkpoint each completed chunk.

    Keep workers=1 on CPU unless a local benchmark proves otherwise. GPU users can
    benchmark 2-4 workers; CTranslate2's num_workers enables concurrent requests.
    Results are reassembled in source order, independent of completion order.
    """
    if model_size not in SUPPORTED_MODELS:
        raise ValueError(f"model_size must be one of: {', '.join(sorted(SUPPORTED_MODELS))}")
    if not 30 <= chunk_seconds <= 900:
        raise ValueError("chunk_seconds must be between 30 and 900.")
    if not 1 <= beam_size <= 10:
        raise ValueError("beam_size must be between 1 and 10.")
    if not 1 <= cpu_threads <= 8:
        raise ValueError("cpu_threads must be between 1 and 8.")
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4.")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SpeechRecognitionUnavailableError(
            'Speech dependencies are missing. Install with: pip install -e ".[speech]"'
        ) from exc

    try:
        with tempfile.TemporaryDirectory(prefix="tip_audio_chunks_") as temporary_dir:
            chunks = _split_audio(audio_path, Path(temporary_dir), chunk_seconds)
            active_checkpoint_dir = None
            if checkpoint_dir is not None:
                config = json.dumps(
                    {
                        "audio_sha256": _audio_fingerprint(audio_path),
                        "model_size": model_size,
                        "language": language,
                        "device": device,
                        "compute_type": compute_type,
                        "chunk_seconds": chunk_seconds,
                        "beam_size": beam_size,
                        "cpu_threads": cpu_threads,
                        "prompt_version": "trading_terminology_prompt_v1",
                    },
                    sort_keys=True,
                ).encode("utf-8")
                config_id = hashlib.sha256(config).hexdigest()
                active_checkpoint_dir = Path(checkpoint_dir) / config_id

            pending: list[tuple[int, Path, Path | None]] = []
            results: dict[int, dict[str, Any]] = {}
            for chunk_index, chunk_path in enumerate(chunks):
                checkpoint_path = (
                    active_checkpoint_dir / f"chunk_{chunk_index:05d}.json"
                    if active_checkpoint_dir is not None else None
                )
                checkpoint = (
                    _read_chunk_checkpoint(checkpoint_path)
                    if checkpoint_path is not None else None
                )
                if checkpoint is None:
                    pending.append((chunk_index, chunk_path, checkpoint_path))
                else:
                    results[chunk_index] = checkpoint

            model = None
            if pending:
                model = WhisperModel(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                    num_workers=workers,
                )

            def run_chunk(item: tuple[int, Path, Path | None]) -> tuple[int, dict[str, Any]]:
                chunk_index, chunk_path, checkpoint_path = item
                assert model is not None
                segments_iter, info = model.transcribe(
                    str(chunk_path),
                    language=language,
                    beam_size=beam_size,
                    vad_filter=True,
                    word_timestamps=False,
                    initial_prompt=TRADING_TERMINOLOGY_PROMPT,
                    condition_on_previous_text=False,
                )
                offset_ms = chunk_index * chunk_seconds * 1000
                chunk_segments = [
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
                    for segment in segments_iter
                ]
                checkpoint = {
                    "language": info.language,
                    "language_probability": info.language_probability,
                    "segments": chunk_segments,
                }
                if checkpoint_path is not None:
                    _write_chunk_checkpoint(checkpoint_path, checkpoint)
                return chunk_index, checkpoint

            if workers == 1:
                for item in pending:
                    index, checkpoint = run_chunk(item)
                    results[index] = checkpoint
            elif pending:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(run_chunk, item) for item in pending]
                    for future in as_completed(futures):
                        index, checkpoint = future.result()
                        results[index] = checkpoint

            all_segments: list[dict[str, Any]] = []
            language_observations: list[dict[str, Any]] = []
            for chunk_index in range(len(chunks)):
                checkpoint = results[chunk_index]
                language_observations.append(
                    {
                        "chunk_index": chunk_index,
                        "language": checkpoint["language"],
                        "language_probability": float(checkpoint["language_probability"]),
                    }
                )
                all_segments.extend(checkpoint["segments"])

            # Use the first chunk as the primary language for backward compatibility.
            first = results[0]
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise SpeechRecognitionError(f"Local speech recognition failed: {exc}") from exc

    return {
        "language": first["language"] or "unknown",
        "language_probability": float(first["language_probability"]),
        "chunk_languages": language_observations,
        "recognition_guidance": "trading_terminology_prompt_v1",
        "workers": workers,
        "segments": all_segments,
    }
