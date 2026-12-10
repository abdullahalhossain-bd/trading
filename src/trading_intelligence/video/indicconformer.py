"""Offline Hindi ASR adapter for the quantized AI4Bharat IndicConformer checkpoint.

The runtime uses a community sherpa-onnx INT8 export derived from the official
AI4Bharat Hindi checkpoint. It is optional and does not alter the Whisper path.
"""

from __future__ import annotations

import time
import wave
from pathlib import Path
from typing import Any

import psutil

from trading_intelligence.video.speech_runtime import ensure_available_ram

MODEL_REPOSITORY = "daxpatel235/sherpa-onnx-indicconformer-hi-ctc-int8"
MODEL_FILENAME = "model.int8.onnx"
TOKENS_FILENAME = "tokens.txt"
SAMPLE_RATE = 16_000
DEFAULT_WINDOW_SECONDS = 15
DEFAULT_MIN_AVAILABLE_RAM_MB = 512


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


def _rss_mb(process: psutil.Process) -> float:
    return round(process.memory_info().rss / (1024 * 1024), 1)


def summarize_windows(segments: list[dict[str, Any]], total_windows: int) -> dict[str, Any]:
    """Summarize emitted and empty windows without treating text length as accuracy."""
    lengths = [len(str(segment.get("text", "")).strip()) for segment in segments]
    emitted = len(segments)
    return {
        "total_windows": total_windows,
        "emitted_windows": emitted,
        "empty_windows": max(0, total_windows - emitted),
        "empty_window_ratio": (
            round(max(0, total_windows - emitted) / total_windows, 4) if total_windows else 0.0
        ),
        "transcript_char_count": sum(lengths),
        "min_segment_char_count": min(lengths) if lengths else 0,
        "max_segment_char_count": max(lengths) if lengths else 0,
        "mean_segment_char_count": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
    }


def transcribe_hindi(
    audio_path: Path,
    *,
    cache_dir: Path | None = None,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    num_threads: int = 2,
    min_available_ram_mb: int = DEFAULT_MIN_AVAILABLE_RAM_MB,
) -> dict[str, Any]:
    """Transcribe 16 kHz mono PCM WAV as Hindi, returning chunk-timestamped segments.

    Short windows cap peak memory and avoid feeding long continuous audio to the
    CTC model in a single request. Timestamps identify the window, not word-level
    alignment; CTC confidence is not exposed by this runtime.
    """
    if window_seconds < 5 or window_seconds > 30:
        raise ValueError("window_seconds must be between 5 and 30.")
    if not 1 <= num_threads <= 4:
        raise ValueError("num_threads must be between 1 and 4.")
    if min_available_ram_mb < 256:
        raise ValueError("min_available_ram_mb must be at least 256.")
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    process = psutil.Process()
    rss_before_mb = _rss_mb(process)
    available_ram_before_mb = ensure_available_ram(min_available_ram_mb)
    setup_started = time.perf_counter()
    np, sherpa_onnx, hf_hub_download = _load_dependencies()
    model_path, tokens_path = _download_model(hf_hub_download, cache_dir)
    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=model_path,
        tokens=tokens_path,
        num_threads=num_threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )
    model_setup_seconds = time.perf_counter() - setup_started
    rss_after_setup_mb = _rss_mb(process)
    sampled_peak_rss_mb = max(rss_before_mb, rss_after_setup_mb)
    available_ram_after_setup_mb = ensure_available_ram(min_available_ram_mb)

    segments: list[dict[str, Any]] = []
    total_windows = 0
    inference_started = time.perf_counter()
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError("IndicConformer expects 16-bit mono PCM WAV audio.")
        if wav_file.getframerate() != SAMPLE_RATE:
            raise ValueError("IndicConformer expects 16 kHz audio; resample before inference.")
        total_frames = wav_file.getnframes()
        window_frames = window_seconds * SAMPLE_RATE
        while True:
            start_frame = total_windows * window_frames
            if start_frame >= total_frames:
                break
            ensure_available_ram(min_available_ram_mb)
            wav_file.setpos(start_frame)
            raw = wav_file.readframes(min(window_frames, total_frames - start_frame))
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            text = str(stream.result.text or "").strip()
            end_frame = start_frame + len(samples)
            if text:
                segments.append(
                    {
                        "start_ms": round(start_frame * 1000 / SAMPLE_RATE),
                        "end_ms": round(end_frame * 1000 / SAMPLE_RATE),
                        "timestamp_basis": "audio_window",
                        "text": text,
                        "chunk_index": total_windows,
                        "language": "hi",
                        "engine": "ai4bharat_indicconformer_hi_ctc_int8",
                    }
                )
            total_windows += 1
            sampled_peak_rss_mb = max(sampled_peak_rss_mb, _rss_mb(process))

    inference_seconds = time.perf_counter() - inference_started
    rss_after_inference_mb = _rss_mb(process)
    sampled_peak_rss_mb = max(sampled_peak_rss_mb, rss_after_inference_mb)
    return {
        "engine": "ai4bharat_indicconformer_hi_ctc_int8",
        "language": "hi",
        "sample_rate": SAMPLE_RATE,
        "window_seconds": window_seconds,
        "num_threads": num_threads,
        "min_available_ram_mb": min_available_ram_mb,
        "available_ram_before_mb": available_ram_before_mb,
        "available_ram_after_setup_mb": available_ram_after_setup_mb,
        "rss_before_mb": rss_before_mb,
        "rss_after_setup_mb": rss_after_setup_mb,
        "rss_after_inference_mb": rss_after_inference_mb,
        "sampled_peak_rss_mb": sampled_peak_rss_mb,
        "model_setup_seconds": round(model_setup_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        **summarize_windows(segments, total_windows),
        "segments": segments,
        "transcript_text": " ".join(item["text"] for item in segments),
        "confidence_available": False,
        "timestamp_precision": "window-level",
        "model_repository": MODEL_REPOSITORY,
    }
