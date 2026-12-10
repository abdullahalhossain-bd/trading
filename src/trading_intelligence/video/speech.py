import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any


class SpeechRecognitionUnavailableError(RuntimeError):
    """Raised when the optional faster-whisper package is unavailable."""


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition fails."""


class SpeechRecognitionBusyError(SpeechRecognitionError):
    """Raised when another process already owns the local ASR slot."""


class InsufficientMemoryError(SpeechRecognitionError):
    """Raised when available RAM is below the configured ASR safety floor."""


SUPPORTED_MODELS = {"tiny", "base", "small", "medium", "large-v3"}
DEFAULT_CHUNK_SECONDS = 300
DEFAULT_PARALLEL_WORKERS = 1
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


def _audio_fingerprint(audio_path: Path) -> str:
    """Hash the source audio so checkpoints cannot be reused for different media."""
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
    temporary_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def _transcribe_chunk(
    model: Any,
    chunk_path: Path,
    chunk_index: int,
    chunk_seconds: int,
    *,
    language: str | None,
    beam_size: int,
    vad_filter: bool = True,
    prompt_mode: str = "trading",
    min_available_ram_mb: int = 1536,
    chunk_start_seconds: float | None = None,
) -> dict[str, Any]:
    """Run one independent chunk; CTranslate2 worker slots handle concurrent inference."""

    def run(candidate_language: str | None):
        from trading_intelligence.video.speech_runtime import ensure_available_ram

        ensure_available_ram(min_available_ram_mb)
        iterator, detected = model.transcribe(
            str(chunk_path),
            language=candidate_language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            word_timestamps=False,
            initial_prompt=TRADING_TERMINOLOGY_PROMPT if prompt_mode == "trading" else None,
            condition_on_previous_text=False,
        )
        return list(iterator), detected

    raw_segments, info = run(language)
    language_fallback = False
    if language is not None and float(info.language_probability) < 0.55:
        auto_segments, auto_info = run(None)
        if (
            auto_segments
            and float(auto_info.language_probability) >= float(info.language_probability) + 0.15
        ):
            raw_segments, info = auto_segments, auto_info
            language_fallback = True
    offset_ms = round(
        (chunk_start_seconds if chunk_start_seconds is not None else chunk_index * chunk_seconds)
        * 1000
    )
    segments = [
        {
            "start_ms": max(0, offset_ms + round(segment.start * 1000)),
            "end_ms": max(0, offset_ms + round(segment.end * 1000)),
            "timestamp_basis": "video_playback_time",
            "text": segment.text.strip(),
            "chunk_index": chunk_index,
            "language": info.language,
            "language_probability": info.language_probability,
            "avg_logprob": segment.avg_logprob,
            "no_speech_prob": segment.no_speech_prob,
        }
        for segment in raw_segments
    ]
    return {
        "language": info.language,
        "language_probability": info.language_probability,
        "language_fallback": language_fallback,
        "segments": segments,
    }


def _detect_audio_silence(audio_path: Path) -> tuple[float | None, list[dict[str, float]]]:
    """Return source duration and FFmpeg silence intervals without changing audio."""
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        return None, []
    try:
        probe = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
            check=False, capture_output=True, text=True, timeout=30)
        duration = float(probe.stdout.strip()) if probe.returncode == 0 else None
        result = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-i", str(audio_path),
            "-af", "silencedetect=noise=-40dB:d=2", "-f", "null", "-"],
            check=False, capture_output=True, text=True, timeout=3600)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, []
    if result.returncode != 0:
        return duration, []
    starts = [float(v) for v in re.findall(r"silence_start: ([0-9.]+)", result.stderr)]
    ends = [float(v) for v in re.findall(r"silence_end: ([0-9.]+)", result.stderr)]
    intervals = []
    for i, start in enumerate(starts):
        end = ends[i] if i < len(ends) else duration
        if end is not None and end > start:
            intervals.append({"start_seconds": start, "end_seconds": min(end, duration or end)})
    return duration, intervals


def _speech_coverage_diagnostics(segments: list[dict[str, Any]], duration: float | None,
                                 silences: list[dict[str, float]]) -> dict[str, Any]:
    """Flag long transcript gaps not substantially explained by detected silence."""
    if not duration or duration <= 0:
        return {"available": False, "unexplained_gap_count": 0, "unexplained_gaps": []}
    valid = [x for x in segments if isinstance(x.get("start_ms"), (int, float))
             and isinstance(x.get("end_ms"), (int, float))]
    valid.sort(key=lambda x: x["start_ms"])
    gaps, cursor = [], 0.0
    for item in valid:
        start = max(0.0, min(duration, float(item["start_ms"]) / 1000))
        end = max(start, min(duration, float(item["end_ms"]) / 1000))
        if start - cursor >= 20.0:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= 20.0:
        gaps.append((cursor, duration))
    unexplained = []
    for start, end in gaps:
        span = end - start
        silent = sum(max(0.0, min(end, x["end_seconds"]) - max(start, x["start_seconds"]))
                     for x in silences)
        ratio = silent / span
        if ratio < 0.5:
            unexplained.append({"start_seconds": round(start, 3), "end_seconds": round(end, 3),
                "duration_seconds": round(span, 3), "detected_silence_ratio": round(ratio, 3)})
    return {"available": True, "long_gap_threshold_seconds": 20,
        "silence_threshold": "-40dB for at least 2 seconds",
        "unexplained_gap_count": len(unexplained), "unexplained_gaps": unexplained,
        "review_required": bool(unexplained), "policy": "flag_only_never_auto_fill_or_delete"}
def _merge_overlapping_segments(
    segments: list[dict[str, Any]], *, boundary_tolerance_ms: int = 750
) -> tuple[list[dict[str, Any]], int]:
    """Remove only near-identical transcript duplicates created at chunk boundaries.

    A candidate must have normalized identical text and temporally overlap (or
    begin within the configured boundary tolerance). Distinct wording is retained.
    """
    ordered = sorted(segments, key=lambda item: (item.get("start_ms", 0), item.get("end_ms", 0)))
    merged: list[dict[str, Any]] = []
    duplicate_count = 0
    for candidate in ordered:
        text = " ".join(str(candidate.get("text", "")).casefold().split())
        match_index = None
        for index in range(max(0, len(merged) - 8), len(merged)):
            previous = merged[index]
            previous_text = " ".join(str(previous.get("text", "")).casefold().split())
            if not text or text != previous_text:
                continue
            previous_end = int(previous.get("end_ms", 0))
            candidate_start = int(candidate.get("start_ms", 0))
            if candidate_start <= previous_end + boundary_tolerance_ms:
                match_index = index
                break
        if match_index is None:
            merged.append(dict(candidate))
            continue
        duplicate_count += 1
        previous = merged[match_index]
        # Keep the higher-confidence representation; never concatenate duplicate text.
        old_score = float(previous.get("avg_logprob", -999.0))
        new_score = float(candidate.get("avg_logprob", -999.0))
        if new_score > old_score:
            merged[match_index] = dict(candidate)
    return merged, duplicate_count


def _speech_quality_diagnostics(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Flag suspicious ASR output for review without deleting potentially valid speech."""
    flagged_indices: set[int] = set()
    low_confidence_count = 0
    high_no_speech_count = 0
    repeated_text_count = 0
    previous_text = ""

    for index, segment in enumerate(segments):
        text = " ".join(str(segment.get("text", "")).casefold().split())
        avg_logprob = segment.get("avg_logprob")
        no_speech_prob = segment.get("no_speech_prob")

        if isinstance(avg_logprob, (int, float)) and avg_logprob < -1.0:
            low_confidence_count += 1
            flagged_indices.add(index)
        if isinstance(no_speech_prob, (int, float)) and no_speech_prob >= 0.6:
            high_no_speech_count += 1
            flagged_indices.add(index)

        tokens = text.split()
        repeated_single_token = len(tokens) >= 3 and len(set(tokens)) == 1
        repeated_adjacent_text = bool(text) and text == previous_text
        if repeated_single_token or repeated_adjacent_text:
            repeated_text_count += 1
            flagged_indices.add(index)
        previous_text = text

    return {
        "segment_count": len(segments),
        "low_confidence_segment_count": low_confidence_count,
        "high_no_speech_probability_segment_count": high_no_speech_count,
        "repeated_text_candidate_count": repeated_text_count,
        "flagged_segment_indices": sorted(flagged_indices),
        "review_required": bool(flagged_indices),
        "policy": "flag_only_never_auto_delete",
    }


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
    parallel_workers: int = DEFAULT_PARALLEL_WORKERS,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    vad_filter: bool = True,
    prompt_mode: str = "trading",
    min_available_ram_mb: int = 1536,
) -> dict[str, Any]:
    """Transcribe chunks concurrently, checkpoint each result, and resume safely.

    parallel_workers controls both the CTranslate2 worker pool and the number of
    concurrent chunk requests. Increase it only after benchmarking the target
    machine; GPU memory and CPU thread contention can make larger values slower.
    """
    if model_size not in SUPPORTED_MODELS:
        raise ValueError(f"model_size must be one of: {', '.join(sorted(SUPPORTED_MODELS))}")
    if not 30 <= chunk_seconds <= 900:
        raise ValueError("chunk_seconds must be between 30 and 900.")
    if not 1 <= beam_size <= 10:
        raise ValueError("beam_size must be between 1 and 10.")
    if not 1 <= cpu_threads <= 8:
        raise ValueError("cpu_threads must be between 1 and 8.")
    if not 1 <= parallel_workers <= 12:
        raise ValueError("parallel_workers must be between 1 and 12.")
    if prompt_mode not in {"trading", "none"}:
        raise ValueError("prompt_mode must be 'trading' or 'none'.")
    if min_available_ram_mb < 256:
        raise ValueError("min_available_ram_mb must be at least 256.")
    from trading_intelligence.video.speech_runtime import (
        acquire_asr_slot,
        clear_whisper_model_cache,
        get_whisper_model,
        release_asr_slot,
        release_whisper_model_cache_if_memory_low,
    )

    started_at = time.perf_counter()
    model_load_seconds = 0.0
    inference_seconds = 0.0
    chunking_seconds = 0.0
    acquire_asr_slot()
    try:
        chunking_started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="tip_audio_chunks_") as temporary_dir:
            if checkpoint_dir is not None:
                from trading_intelligence.video.audio import extract_audio_chunks

                chunk_manifest = extract_audio_chunks(
                    audio_path,
                    Path(checkpoint_dir) / "audio_chunks",
                    chunk_seconds=chunk_seconds,
                )
                chunk_records = chunk_manifest["chunks"]
                chunks = [Path(item["path"]) for item in chunk_records]
                chunk_offsets = [
                    float(item.get("start_seconds", index * chunk_seconds))
                    for index, item in enumerate(chunk_records)
                ]
            else:
                chunks = _split_audio(audio_path, Path(temporary_dir), chunk_seconds)
                chunk_offsets = [index * chunk_seconds for index in range(len(chunks))]
            chunking_seconds = time.perf_counter() - chunking_started
            active_checkpoint_dir = None
            if checkpoint_dir is not None:
                fingerprint = _audio_fingerprint(audio_path)
                config = json.dumps(
                    {
                        "audio_sha256": fingerprint,
                        "model_size": model_size,
                        "language": language,
                        "device": device,
                        "compute_type": compute_type,
                        "chunk_seconds": chunk_seconds,
                        "chunk_overlap_seconds": 0.5,
                        "silence_aware_chunking": True,
                        "beam_size": beam_size,
                        "cpu_threads": cpu_threads,
                        "parallel_workers": parallel_workers,
                        "vad_filter": vad_filter,
                        "prompt_mode": prompt_mode,
                        "prompt_version": (
                            "trading_terminology_prompt_v1" if prompt_mode == "trading" else "none"
                        ),
                    },
                    sort_keys=True,
                ).encode("utf-8")
                config_id = hashlib.sha256(config).hexdigest()
                active_checkpoint_dir = Path(checkpoint_dir) / config_id

            chunk_results: dict[int, dict[str, Any]] = {}
            pending: dict[int, tuple[Path, Path | None, float]] = {}
            for chunk_index, chunk_path in enumerate(chunks):
                checkpoint_path = (
                    active_checkpoint_dir / f"chunk_{chunk_index:05d}.json"
                    if active_checkpoint_dir is not None
                    else None
                )
                checkpoint = (
                    _read_chunk_checkpoint(checkpoint_path) if checkpoint_path is not None else None
                )
                if checkpoint is not None and checkpoint.get("chunk_sha256") != _audio_fingerprint(
                    chunk_path
                ):
                    checkpoint = None
                if checkpoint is not None:
                    chunk_results[chunk_index] = checkpoint
                else:
                    pending[chunk_index] = (chunk_path, checkpoint_path, chunk_offsets[chunk_index])

            if progress_callback is not None:
                progress_callback(
                    {
                        "status": "running" if pending else "completed",
                        "total_chunks": len(chunks),
                        "completed_chunks": len(chunk_results),
                        "completed_chunk_indices": sorted(chunk_results),
                        "parallel_workers": parallel_workers,
                        "chunk_seconds": chunk_seconds,
                        "progress_percent": round(100 * len(chunk_results) / len(chunks)),
                    }
                )

            if pending:
                model_load_started = time.perf_counter()
                model = get_whisper_model(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                    parallel_workers=parallel_workers,
                    min_available_ram_mb=min_available_ram_mb,
                )
                model_load_seconds = time.perf_counter() - model_load_started
                inference_started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                    pending_items = iter(pending.items())
                    futures = {}

                    def submit_available() -> None:
                        while len(futures) < parallel_workers:
                            try:
                                chunk_index, (chunk_path, checkpoint_path, chunk_start_seconds) = next(
                                pending_items
                            )
                            except StopIteration:
                                return
                            future = executor.submit(
                                _transcribe_chunk,
                                model,
                                chunk_path,
                                chunk_index,
                                chunk_seconds,
                                language=language,
                                beam_size=beam_size,
                                vad_filter=vad_filter,
                                prompt_mode=prompt_mode,
                                min_available_ram_mb=min_available_ram_mb,
                                chunk_start_seconds=chunk_start_seconds,
                            )
                            futures[future] = (chunk_index, checkpoint_path)

                    submit_available()
                    while futures:
                        completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                        for future in completed:
                            chunk_index, checkpoint_path = futures.pop(future)
                            result = future.result()
                            if checkpoint_path is not None:
                                result["chunk_sha256"] = _audio_fingerprint(pending[chunk_index][0])
                                _write_chunk_checkpoint(checkpoint_path, result)
                            chunk_results[chunk_index] = result
                            if progress_callback is not None:
                                progress_callback(
                                    {
                                        "status": (
                                            "completed"
                                            if len(chunk_results) == len(chunks)
                                            else "running"
                                        ),
                                        "total_chunks": len(chunks),
                                        "completed_chunks": len(chunk_results),
                                        "completed_chunk_indices": sorted(chunk_results),
                                        "parallel_workers": parallel_workers,
                                        "chunk_seconds": chunk_seconds,
                                        "progress_percent": round(
                                            100 * len(chunk_results) / len(chunks)
                                        ),
                                    }
                                )
                        submit_available()
                inference_seconds = time.perf_counter() - inference_started

            all_segments: list[dict[str, Any]] = []
            language_observations: list[dict[str, Any]] = []
            detected_language = language
            language_probability = 0.0
            for chunk_index in range(len(chunks)):
                result = chunk_results[chunk_index]
                info_language = result["language"]
                info_probability = float(result["language_probability"])
                language_observations.append(
                    {
                        "chunk_index": chunk_index,
                        "language": info_language,
                        "language_probability": info_probability,
                        "language_fallback": bool(result.get("language_fallback")),
                    }
                )
                if chunk_index == 0 or detected_language is None:
                    detected_language = info_language
                all_segments.extend(result["segments"])
            language_probability = sum(
                item["language_probability"] for item in language_observations
            ) / len(language_observations)
    except SpeechRecognitionUnavailableError:
        raise
    except (SpeechRecognitionBusyError, InsufficientMemoryError):
        clear_whisper_model_cache()
        raise
    except MemoryError as exc:
        clear_whisper_model_cache()
        raise InsufficientMemoryError(
            "The ASR runtime ran out of memory. Close memory-heavy applications and retry."
        ) from exc
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        clear_whisper_model_cache()
        message = str(exc)
        memory_error_tokens = ("mkl_malloc", "out of memory", "bad_alloc")
        if any(token in message.casefold() for token in memory_error_tokens):
            raise InsufficientMemoryError(
                "The ASR runtime could not allocate enough memory. Close memory-heavy "
                "applications, keep one ASR worker, and retry."
            ) from exc
        raise SpeechRecognitionError(f"Local speech recognition failed: {exc}") from exc
    finally:
        # Drop references held by the completed futures and submit closure before
        # checking the cache. Otherwise the local model reference can keep the
        # native CTranslate2 allocation alive after the cache is cleared.
        try:
            futures.clear()
        except UnboundLocalError:
            pass
        submit_available = None
        model = None
        try:
            release_whisper_model_cache_if_memory_low(min_available_ram_mb)
        finally:
            release_asr_slot()

    audio_duration_seconds, silence_intervals = _detect_audio_silence(audio_path)
    return {
        "language": detected_language or "unknown",
        "language_probability": language_probability,
        "chunk_languages": language_observations,
        "recognition_guidance": (
            "trading_terminology_prompt_v1" if prompt_mode == "trading" else "none"
        ),
        "parallel_workers": parallel_workers,
        "vad_filter": vad_filter,
        "performance": {
            "chunking_seconds": round(chunking_seconds, 3),
            "model_load_seconds": round(model_load_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "total_seconds": round(time.perf_counter() - started_at, 3),
        },
        "language_fallback_count": sum(
            1 for item in language_observations if item["language_fallback"]
        ),
        "languages_detected": sorted({item["language"] for item in language_observations}),
        "timeline": {"origin": "source_video_start", "unit": "milliseconds"},
        "segments": all_segments,
        "quality_diagnostics": _speech_quality_diagnostics(all_segments),
        "coverage_diagnostics": _speech_coverage_diagnostics(
            all_segments, audio_duration_seconds, silence_intervals
        ),
    }
