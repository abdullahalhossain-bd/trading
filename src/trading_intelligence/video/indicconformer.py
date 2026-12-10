"""Offline Hindi ASR adapter for the quantized AI4Bharat IndicConformer checkpoint.

The runtime uses a community sherpa-onnx INT8 export derived from the official
AI4Bharat Hindi checkpoint. It is optional and does not alter the Whisper path.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

MODEL_REPOSITORY = "daxpatel235/sherpa-onnx-indicconformer-hi-ctc-int8"
MODEL_FILENAME = "model.int8.onnx"
TOKENS_FILENAME = "tokens.txt"
SAMPLE_RATE = 16_000
DEFAULT_WINDOW_SECONDS = 30
AUTO_THREAD_3_MIN_RAM_MB = 1792
AUTO_THREAD_2_MIN_RAM_MB = 1280


class IndicConformerInsufficientMemoryError(RuntimeError):
    """Raised when automatic CPU-thread selection cannot preserve a safe RAM reserve."""


def _resolve_num_threads(num_threads: int | None, available_ram_mb: int | None = None) -> int:
    """Resolve automatic threading conservatively from currently available host RAM."""
    if num_threads is not None:
        if not 1 <= num_threads <= 4:
            raise ValueError(
                "num_threads must be between 1 and 4, or None for automatic selection."
            )
        return num_threads
    if available_ram_mb is None:
        import psutil

        available_ram_mb = int(psutil.virtual_memory().available // (1024 * 1024))
    if available_ram_mb >= AUTO_THREAD_3_MIN_RAM_MB:
        return 3
    if available_ram_mb >= AUTO_THREAD_2_MIN_RAM_MB:
        return 2
    raise IndicConformerInsufficientMemoryError(
        "Automatic IndicConformer inference requires at least "
        f"{AUTO_THREAD_2_MIN_RAM_MB} MiB available RAM; found {available_ram_mb} MiB. "
        "Retry later when more RAM is available."
    )


class IndicConformerUnavailableError(RuntimeError):
    """Raised when optional IndicConformer dependencies or model files are unavailable."""


def _load_dependencies() -> tuple[Any, Any, Any]:
    try:
        import numpy as np
        import sherpa_onnx
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise IndicConformerUnavailableError(
            "Install the optional Hindi ASR dependencies with `pip install -e .[speech-indic]`."
        ) from exc
    return np, sherpa_onnx, hf_hub_download


def _download_model(hf_hub_download: Any, cache_dir: Path | None) -> tuple[str, str]:
    kwargs = {"repo_id": MODEL_REPOSITORY}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    try:
        model_path = hf_hub_download(filename=MODEL_FILENAME, **kwargs)
        tokens_path = hf_hub_download(filename=TOKENS_FILENAME, **kwargs)
    except Exception as exc:
        raise IndicConformerUnavailableError(
            f"Could not download {MODEL_REPOSITORY}; check network access and model availability."
        ) from exc
    return model_path, tokens_path


def transcribe_hindi(
    audio_path: Path,
    *,
    cache_dir: Path | None = None,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    num_threads: int | None = 2,
    regions_ms: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Transcribe selected 16 kHz mono PCM WAV windows as Hindi.

    If regions_ms is supplied, only fixed windows intersecting those Hindi candidate
    regions are decoded. This keeps the second engine focused on Hindi portions of a
    mixed-language recording. Timestamps are window-level, not word-level.
    """
    if window_seconds < 5 or window_seconds > 60:
        raise ValueError("window_seconds must be between 5 and 60.")
    if regions_ms is not None and any(start < 0 or end <= start for start, end in regions_ms):
        raise ValueError("regions_ms must contain non-negative, increasing intervals.")
    effective_num_threads = _resolve_num_threads(num_threads)
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    np, sherpa_onnx, hf_hub_download = _load_dependencies()
    model_path, tokens_path = _download_model(hf_hub_download, cache_dir)
    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=model_path,
        tokens=tokens_path,
        num_threads=effective_num_threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )

    segments: list[dict[str, Any]] = []
    selected_windows = 0
    total_windows = 0
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError("IndicConformer expects 16-bit mono PCM WAV audio.")
        if wav_file.getframerate() != SAMPLE_RATE:
            raise ValueError("IndicConformer expects 16 kHz audio; resample before inference.")
        total_frames = wav_file.getnframes()
        window_frames = window_seconds * SAMPLE_RATE
        chunk_index = 0
        while True:
            start_frame = chunk_index * window_frames
            if start_frame >= total_frames:
                break
            end_frame = min(start_frame + window_frames, total_frames)
            start_ms = round(start_frame * 1000 / SAMPLE_RATE)
            end_ms = round(end_frame * 1000 / SAMPLE_RATE)
            total_windows += 1
            should_decode = regions_ms is None or any(
                start_ms < region_end and end_ms > region_start
                for region_start, region_end in regions_ms
            )
            if should_decode:
                wav_file.setpos(start_frame)
                raw = wav_file.readframes(end_frame - start_frame)
                if not raw:
                    break
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                stream = recognizer.create_stream()
                stream.accept_waveform(SAMPLE_RATE, samples)
                recognizer.decode_stream(stream)
                text = str(stream.result.text or "").strip()
                selected_windows += 1
                if text:
                    segments.append(
                        {
                            "start_ms": start_ms,
                            "end_ms": end_ms,
                            "timestamp_basis": "audio_window",
                            "text": text,
                            "chunk_index": chunk_index,
                            "language": "hi",
                            "engine": "ai4bharat_indicconformer_hi_ctc_int8",
                        }
                    )
            chunk_index += 1

    return {
        "engine": "ai4bharat_indicconformer_hi_ctc_int8",
        "language": "hi",
        "sample_rate": SAMPLE_RATE,
        "window_seconds": window_seconds,
        "num_threads": effective_num_threads,
        "selected_windows": selected_windows,
        "total_windows": total_windows,
        "segments": segments,
        "transcript_text": " ".join(item["text"] for item in segments),
        "confidence_available": False,
        "timestamp_precision": "window-level",
        "model_repository": MODEL_REPOSITORY,
    }
