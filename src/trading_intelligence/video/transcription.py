"""Application service for transcribing a stored video."""

from __future__ import annotations

import json
import math
import os
import wave

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models import Video
from trading_intelligence.governance.audit import append_audit
from trading_intelligence.video.audio import AudioProcessingError, extract_audio
from trading_intelligence.video.dual_engine import run_hindi_candidate_pass
from trading_intelligence.video.language_detection import analyze_script_quality
from trading_intelligence.video.speech import (
    ASR_PIPELINE_VERSION,
    DEFAULT_CHUNK_OVERRIDE_THRESHOLD,
    DEFAULT_LANGUAGE_SWITCH_THRESHOLD,
    DEFAULT_LANGUAGE_WINDOW_SECONDS,
    InsufficientMemoryError,
    SpeechRecognitionBusyError,
    SpeechRecognitionError,
    SpeechRecognitionUnavailableError,
    parse_language_hints,
    transcribe_audio,
)
from trading_intelligence.video.stage_checkpoints import write_json_atomic
from trading_intelligence.video.storage import VideoStorage, VideoStorageError
from trading_intelligence.video.transcript_formatting import format_timestamped_transcript
from trading_intelligence.video.transcript_refinement import refine_segments
from trading_intelligence.video.transcript_validation import diagnose_segments


def _persist_chunk_progress(video: Video, session: Session, progress: dict) -> None:
    """Persist chunk-level progress so API clients can poll it while ASR runs."""
    # Another video-analysis stream may update automatic_processing while ASR runs.
    # Refresh the JSON column before merging so chunk progress is not overwritten.
    refresh = getattr(session, "refresh", None)
    if callable(refresh):
        refresh(video, attribute_names=["metadata_json"])
    metadata = dict(video.metadata_json or {})
    transcription = dict(metadata.get("transcription") or {})
    transcription["status"] = "processing"
    transcription["chunk_progress"] = progress
    metadata["transcription"] = transcription
    video.metadata_json = metadata
    session.commit()


def _validate_transcript(result: dict, audio_duration: float) -> dict:
    """Attach deterministic timestamp and transcript-quality diagnostics."""
    segments = refine_segments(
        result.get("segments") or [],
        trading_terms=result.get("language") in {"hi", "bn"},
    )
    result["segments"] = segments
    aligned_segments = sum(bool(segment.get("words")) for segment in segments)
    word_count = sum(
        len(segment.get("words") or [])
        for segment in segments
        if isinstance(segment.get("words"), list)
    )
    word_alignment_coverage = aligned_segments / len(segments) if segments else 0.0
    result["word_alignment"] = {
        "enabled": bool(result.get("word_timestamps")),
        "segment_count": len(segments),
        "aligned_segment_count": aligned_segments,
        "word_count": word_count,
        "segment_coverage": round(word_alignment_coverage, 4),
    }
    warnings: list[str] = list(result.get("asr_warnings") or [])
    script_quality = analyze_script_quality(segments, result.get("language"))
    segment_diagnostics = diagnose_segments(segments)
    result["quality_diagnostics"] = {
        **(result.get("quality_diagnostics") or {}),
        **script_quality,
        **segment_diagnostics,
    }
    result["transcript_text"] = format_timestamped_transcript(segments)
    invalid_timestamps = 0
    overlaps = 0
    duplicates = 0
    empty_segments = 0
    previous_end = -1
    previous_text = ""
    for segment in segments:
        start, end = segment.get("start_ms"), segment.get("end_ms")
        text = " ".join(str(segment.get("text") or "").casefold().split())
        valid = (
            isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and math.isfinite(float(start))
            and math.isfinite(float(end))
            and start >= 0
            and end > start
            and end <= audio_duration * 1000 + 500
        )
        if not valid:
            invalid_timestamps += 1
        elif start < previous_end:
            overlaps += 1
        if not text:
            empty_segments += 1
        if text and text == previous_text:
            duplicates += 1
        if isinstance(end, (int, float)):
            previous_end = max(previous_end, end)
        if text:
            previous_text = text
    if not segments:
        warnings.append("empty_transcript")
    elif result.get("word_timestamps") and aligned_segments < len(segments):
        warnings.append("incomplete_word_alignment")
    if invalid_timestamps:
        warnings.append("invalid_timestamps")
    if overlaps:
        warnings.append("overlapping_segments")
    if duplicates:
        warnings.append("consecutive_duplicate_segments")
    if empty_segments:
        warnings.append("empty_segments")
    logprobs = [
        float(segment["avg_logprob"])
        for segment in segments
        if isinstance(segment.get("avg_logprob"), (int, float))
    ]
    no_speech = [
        float(segment["no_speech_prob"])
        for segment in segments
        if isinstance(segment.get("no_speech_prob"), (int, float))
    ]
    mean_logprob = sum(logprobs) / len(logprobs) if logprobs else None
    mean_no_speech = sum(no_speech) / len(no_speech) if no_speech else None
    if mean_logprob is not None and mean_logprob < -1.0:
        warnings.append("low_average_log_probability")
    if mean_no_speech is not None and mean_no_speech > 0.5:
        warnings.append("high_no_speech_probability")
    script_mismatches = int(
        (result.get("quality_diagnostics") or {}).get("script_mismatch_segment_count", 0)
    )
    if script_mismatches:
        warnings.append("script_language_mismatch")
    if segment_diagnostics["long_segment_review_count"]:
        warnings.append("long_segments_need_review")
    quality = {
        "audio_duration_seconds": round(audio_duration, 3),
        "segment_count": len(segments),
        "word_count": word_count,
        "word_aligned_segment_count": aligned_segments,
        "word_alignment_coverage": round(word_alignment_coverage, 4),
        "invalid_timestamp_count": invalid_timestamps,
        "overlap_count": overlaps,
        "consecutive_duplicate_count": duplicates,
        "empty_segment_count": empty_segments,
        "script_mismatch_count": script_mismatches,
        "long_segment_review_count": segment_diagnostics["long_segment_review_count"],
        "low_confidence_review_count": segment_diagnostics["low_confidence_review_count"],
        "mean_avg_logprob": round(mean_logprob, 4) if mean_logprob is not None else None,
        "mean_no_speech_probability": (
            round(mean_no_speech, 4) if mean_no_speech is not None else None
        ),
        "warnings": warnings,
    }
    result["quality"] = quality
    result["status"] = "completed_needs_review" if warnings else "completed"
    return result


def _transcribe_with_backend(
    audio_path,
    *,
    settings,
    model_size: str,
    language: str | None,
    local_kwargs: dict,
) -> tuple[dict, dict]:
    """Select the configured ASR backend and normalize its result."""
    backend = str(getattr(settings, "speech_backend", "local")).strip().lower()
    if backend == "automatic":
        raise ValueError(
            "SPEECH_BACKEND must be 'local' or 'groq', not 'automatic'."
        )

    if backend == "groq":
        api_key = str(getattr(settings, "groq_api_key", "")).strip()
        if not api_key:
            raise SpeechRecognitionUnavailableError(
                "GROQ_API_KEY is required for the Groq ASR backend."
            )

        base_url = str(
            getattr(
                settings,
                "groq_base_url",
                os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            )
        ).rstrip("/")
        model = str(
            getattr(
                settings,
                "groq_whisper_model",
                os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"),
            )
        ).strip()

        from trading_intelligence.video.cloud_transcriber import (
            transcribe_video_zero_local_ram,
        )

        segments = transcribe_video_zero_local_ram(
            audio_path,
            chunk_seconds=int(
                getattr(
                    settings,
                    "speech_chunk_seconds",
                    os.getenv("SPEECH_CHUNK_SECONDS", "300"),
                )
            ),
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        formatted_segments = [
            {
                "id": idx,
                "start": round(float(segment["start_ms"]) / 1000.0, 3),
                "end": round(float(segment["end_ms"]) / 1000.0, 3),
                "start_ms": int(segment["start_ms"]),
                "end_ms": int(segment["end_ms"]),
                "text": str(segment.get("text", "")).strip(),
                "language": language or "unknown",
            }
            for idx, segment in enumerate(segments)
        ]
        result = {
            "text": " ".join(
                segment["text"] for segment in formatted_segments
            ).strip(),
            "segments": formatted_segments,
            "language": language or "unknown",
            "language_probability": 1.0,
            "languages_detected": [language or "unknown"],
            "chunk_languages": [],
            "word_timestamps": False,
            "model_size": model,
            "device": "groq_cloud",
            "compute_type": "cloud_api",
        }
        return result, {"backend": "groq", "model": model}

    if backend != "local":
        raise ValueError(
            f"SPEECH_BACKEND must be 'local' or 'groq', not '{backend}'."
        )

    result = transcribe_audio(
        audio_path,
        model_size=model_size,
        language=language,
        **local_kwargs,
    )
    return result, {"backend": "local", "model": model_size}


def transcribe_video(
    video_id: int,
    session: Session,
    *,
    model_size: str,
    language: str | None = None,
) -> dict:
    """Extract local audio and persist a timestamped, resumable transcript.

    ``language`` is an explicit, user-supplied override only. The detected language is
    stored in the transcription metadata and is never written back to ``Video.language``;
    otherwise one wrong detection would be forced on every later run.
    """
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    if not video.storage_uri:
        raise HTTPException(status_code=409, detail="Video has no local storage file.")

    storage = VideoStorage()
    try:
        source_path = storage.resolve_uri(video.storage_uri)
        output_dir = storage.root / "processed" / f"video_{video.id}" / "audio"
        audio_path = extract_audio(source_path, output_dir / "speech_16khz_mono.wav")
        with wave.open(str(audio_path), "rb") as audio_file:
            audio_duration = audio_file.getnframes() / audio_file.getframerate()
        audio_metadata_path = audio_path.with_suffix(".metadata.json")
        try:
            audio_metadata = json.loads(audio_metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            audio_metadata = None
        settings = get_settings()
        from trading_intelligence.video.speech_runtime import low_memory_profile

        configured_hints = parse_language_hints(getattr(settings, "speech_language_hints", None))
        language_hints = tuple(dict.fromkeys((*configured_hints, "bn", "hi", "en")))
        memory_profile = low_memory_profile(
            requested_chunk_seconds=settings.speech_chunk_seconds,
            requested_workers=settings.speech_parallel_workers,
            requested_min_available_ram_mb=settings.speech_min_available_ram_mb,
            model_size=model_size,
        )
        effective_chunk_seconds = int(memory_profile["chunk_seconds"])
        effective_workers = int(memory_profile["parallel_workers"])
        effective_ram_floor = int(memory_profile["min_available_ram_mb"])
        effective_beam_size = 1 if memory_profile["low_memory_mode"] else settings.speech_beam_size
        effective_language_window = (
            0
            if memory_profile["low_memory_mode"]
            else int(
                getattr(settings, "speech_language_window_seconds", DEFAULT_LANGUAGE_WINDOW_SECONDS)
            )
        )
        result, asr_provider = _transcribe_with_backend(
            audio_path,
            settings=settings,
            model_size=model_size,
            language=language,
            local_kwargs={
                "device": settings.speech_device,
                "compute_type": settings.speech_compute_type,
                "chunk_seconds": effective_chunk_seconds,
                "checkpoint_dir": output_dir / "transcription_chunks",
                "beam_size": effective_beam_size,
                "cpu_threads": settings.speech_cpu_threads,
                "parallel_workers": effective_workers,
                "vad_filter": settings.speech_vad_filter,
                "word_timestamps": getattr(settings, "speech_word_timestamps", True),
                "min_available_ram_mb": effective_ram_floor,
                "language_hints": language_hints,
                "detection_sample_chunks": (1 if memory_profile["low_memory_mode"] else 6),
                "chunk_override_threshold": float(getattr(
                    settings, "speech_chunk_language_override_threshold",
                    DEFAULT_CHUNK_OVERRIDE_THRESHOLD,
                )),
                "language_window_seconds": effective_language_window,
                "language_switch_threshold": float(getattr(
                    settings, "speech_language_switch_threshold",
                    DEFAULT_LANGUAGE_SWITCH_THRESHOLD,
                )),
                "progress_callback": lambda progress: _persist_chunk_progress(
                    video, session, progress
                ),
            },
        )
        if asr_provider["backend"] == "groq":
            hindi_result = {
                "status": "skipped",
                "reason": (
                    "Groq Whisper is the selected ASR provider; "
                    "local Indic reranking is not run."
                ),
                "selected_windows": 0,
                "total_windows": 0,
                "candidate_regions": [],
            }
        else:
            hindi_result = run_hindi_candidate_pass(
                audio_path,
                result.get("segments") or [],
                enabled=getattr(settings, "speech_indic_enabled", True),
                window_seconds=getattr(settings, "speech_indic_window_seconds", 30),
            )
        result["hindi_engine"] = hindi_result
        performance = dict(result.get("performance") or {})
        hindi_seconds = float(hindi_result.get("elapsed_seconds") or 0.0)
        performance["hindi_engine_seconds"] = round(hindi_seconds, 3)
        performance["total_seconds"] = round(
            float(performance.get("total_seconds") or 0.0) + hindi_seconds, 3
        )
        result["performance"] = performance
        if hindi_result["status"] == "unavailable":
            result.setdefault("asr_warnings", []).append("indicconformer_unavailable")
        result = _validate_transcript(result, audio_duration)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (SpeechRecognitionUnavailableError, InsufficientMemoryError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SpeechRecognitionBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (AudioProcessingError, SpeechRecognitionError, VideoStorageError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    transcript_path = output_dir / "transcript.json"
    write_json_atomic(transcript_path, result)

    # Preserve frame-analysis progress written concurrently during transcription.
    refresh = getattr(session, "refresh", None)
    if callable(refresh):
        refresh(video, attribute_names=["metadata_json"])
    updated_metadata = dict(video.metadata_json or {})
    updated_metadata["audio_extraction"] = {
        "status": "completed",
        "path": audio_path.relative_to(storage.root).as_posix(),
        "sample_rate_hz": 16000,
        "channels": 1,
        "duration_seconds": round(audio_duration, 3),
        "source_metadata": audio_metadata,
    }
    updated_metadata["transcription"] = {
        "status": result["status"],
        "quality": result["quality"],
        "memory_profile": memory_profile,
        "model": asr_provider["model"],
        "asr_backend": asr_provider["backend"],
        "asr_pipeline_version": result.get("asr_pipeline_version", ASR_PIPELINE_VERSION),
        "beam_size": effective_beam_size,
        "cpu_threads": settings.speech_cpu_threads,
        "parallel_workers": effective_workers,
        "vad_filter": settings.speech_vad_filter,
        "word_timestamps": getattr(settings, "speech_word_timestamps", True),
        "min_available_ram_mb": effective_ram_floor,
        "chunk_seconds": effective_chunk_seconds,
        "language": result["language"],
        "language_source": "explicit" if language else "detected",
        "language_hints": list(language_hints),
        "language_detection": result.get("language_detection", {}),
        "language_probability": result["language_probability"],
        "languages_detected": result.get("languages_detected", [result["language"]]),
        "language_fallback_count": result.get("language_fallback_count", 0),
        "hindi_engine": {
            "status": hindi_result["status"],
            "engine": hindi_result.get("engine"),
            "selected_windows": hindi_result.get("selected_windows"),
            "total_windows": hindi_result.get("total_windows"),
            "candidate_region_count": len(hindi_result.get("candidate_regions", [])),
        },
        "timeline": result.get(
            "timeline", {"origin": "source_video_start", "unit": "milliseconds"}
        ),
        "chunk_languages": result.get("chunk_languages", []),
        "segment_count": len(result["segments"]),
        "chunk_count": len(result.get("chunk_languages", [])),
        "performance": result.get("performance", {}),
        "checkpointing": "enabled",
        "transcript_path": transcript_path.relative_to(storage.root).as_posix(),
        "chunk_progress": {
            str(index): {"status": "completed"}
            for index in range(len(result.get("chunk_languages", [])))
        },
    }
    video.metadata_json = updated_metadata
    append_audit(
        session,
        actor="local-user",
        action="video.transcribed",
        entity_type="video",
        entity_id=video.id,
        details={
            "model": asr_provider["model"],
            "asr_backend": asr_provider["backend"],
            "beam_size": effective_beam_size,
            "cpu_threads": settings.speech_cpu_threads,
            "parallel_workers": effective_workers,
            "chunk_seconds": effective_chunk_seconds,
            "language": result["language"],
            "language_hints": list(language_hints),
            "segment_count": len(result["segments"]),
            "chunk_count": len(result.get("chunk_languages", [])),
            "hindi_engine_status": hindi_result["status"],
            "performance": result.get("performance", {}),
        },
    )
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=409,
            detail=("The record conflicts with an existing record or references a missing record."),
        ) from exc
    except Exception:
        session.rollback()
        raise
    return {
        "video_id": video.id,
        "status": result["status"],
        "quality": result["quality"],
        "model": asr_provider["model"],
        "asr_backend": asr_provider["backend"],
        "language": result["language"],
        "language_probability": result["language_probability"],
        "language_detection": result.get("language_detection", {}),
        "segment_count": len(result["segments"]),
        "transcript_text": result.get("transcript_text", ""),
        "hindi_engine": hindi_result,
        "quality_diagnostics": result.get("quality_diagnostics", {}),
        "performance": result.get("performance", {}),
        "transcript_path": transcript_path.relative_to(storage.root).as_posix(),
        "segments": result["segments"],
    }
