"""Local background orchestration for automatic video analysis."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError

from trading_intelligence.behavioral_guardrails import compare_raw_vs_guardrailed_backtest
from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.video import Video, VideoEvent
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.learning.auto_self_learning import (
    BacktestSummary,
    LearnedRuleRecord,
    run_auto_self_learning_step,
)
from trading_intelligence.learning.definition_learning import learn_definitions_from_analysis
from trading_intelligence.learning.verified_market_debate import run_verified_mt5_debate
from trading_intelligence.research_backtest import (
    evaluate_cost_sensitivity,
    run_ohlc_research_backtest,
    walk_forward_research_evaluation,
)
from trading_intelligence.strategy_research import compile_profile_to_backtest_rule
from trading_intelligence.video.chart_vision import analyze_chart_frame
from trading_intelligence.video.events import detect_visual_events
from trading_intelligence.video.exness_clock_matcher import find_matching_exness_timestamp
from trading_intelligence.video.frame_dedup import select_chart_keyframes
from trading_intelligence.video.frame_evidence_review import review_frame_evidence
from trading_intelligence.video.frame_timeline import (
    load_frame_timestamp,
    load_frame_timestamps,
)
from trading_intelligence.video.market_clock_calibration import (
    MarketClockCalibrationError,
    enrich_observation_ledger_with_market_clock,
)
from trading_intelligence.video.market_data import MetaTrader5HistoricalCandleProvider
from trading_intelligence.video.observation_ledger import build_observation_ledger
from trading_intelligence.video.price_axis_calibration import map_normalized_y_to_price
from trading_intelligence.video.qwen_transcript_intelligence import (
    TranscriptInterpretationUnavailable,
    interpret_transcript_with_ollama,
)
from trading_intelligence.video.sampling import (
    compute_chart_marking_signature,
    is_new_chart_marking,
    plan_frame_sampling,
    select_chart_ocr_frame_indices,
)
from trading_intelligence.video.speech_visual_fusion import reconcile_zone_speech_evidence
from trading_intelligence.video.stage_checkpoints import (
    begin_stage,
    collect_artifact_records,
    complete_stage,
    fail_stage,
    fingerprint_for,
    write_json_atomic,
)
from trading_intelligence.video.storage import VideoIntegrityError, VideoStorage
from trading_intelligence.video.strategy_research import build_strategy_research_report
from trading_intelligence.video.transcription import transcribe_video
from trading_intelligence.video.zone_evidence import (
    archive_zone_evidence,
    attach_human_corrections,
    build_zone_evidence_document,
)
from trading_intelligence.video.zone_intelligence import analyze_frame_zones

logger = logging.getLogger(__name__)


def _market_timestamp_iso(value: Any) -> str | None:
    """Normalize an explicit timestamp; never assign a timezone to naive values."""
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.isoformat()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, tz=UTC).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.isoformat()
    return None


def _utc_created_at_iso(value: Any) -> str | None:
    """Restore UTC on TimestampMixin values that SQLite returns as naive datetimes."""
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=UTC).isoformat()
    return _market_timestamp_iso(value)


def _right_axis_ocr_candidates(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep raw right-edge OCR candidates for review; do not promote them to prices."""
    width = int(result.get("image_width") or 0)
    height = int(result.get("image_height") or 0)
    words = result.get("words")
    if width <= 0 or height <= 0 or not isinstance(words, list):
        return []
    candidates = []
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get("box"), dict):
            continue
        box = word["box"]
        try:
            left = float(box["left"])
            top = float(box["top"])
            box_width = float(box["width"])
            box_height = float(box["height"])
            confidence = float(word.get("confidence", 0))
        except (KeyError, TypeError, ValueError):
            continue
        center_x = left + box_width / 2
        center_y = top + box_height / 2
        if (
            box_width <= 0
            or box_height <= 0
            or confidence < 0.35
            or center_x < width * 0.90
            or left + box_width < width * 0.96
            or not height * 0.03 <= center_y <= height * 0.97
        ):
            continue
        raw = str(word.get("text") or "").strip().replace(" ", "")
        normalized = raw
        if "," in normalized and "." in normalized:
            normalized = normalized.replace(",", "")
        elif "," in normalized:
            decimal_digits = len(normalized.rsplit(",", 1)[-1])
            normalized = (
                normalized.replace(",", ".") if decimal_digits != 3 else normalized.replace(",", "")
            )
        try:
            price = float(normalized)
        except ValueError:
            continue
        if not math.isfinite(price):
            continue
        candidates.append(
            {
                "pixel_y": round(center_y, 2),
                "price": price,
                "confidence": confidence,
                "raw_text": raw,
            }
        )
    return sorted(candidates, key=lambda item: item["pixel_y"])


def _upsert_video_event(session: Any, event: VideoEvent) -> VideoEvent:
    """Insert or update an event by its deterministic idempotency key."""
    key = event.idempotency_key
    if not key:
        session.add(event)
        return event

    def update_existing(existing: VideoEvent) -> VideoEvent:
        for field in (
            "event_type",
            "timestamp_ms",
            "end_timestamp_ms",
            "description",
            "payload",
            "confidence",
        ):
            setattr(existing, field, getattr(event, field))
        return existing

    existing = session.scalar(select(VideoEvent).where(VideoEvent.idempotency_key == key))
    if existing is not None:
        return update_existing(existing)

    try:
        with session.begin_nested():
            session.add(event)
            session.flush()
        return event
    except IntegrityError:
        existing = session.scalar(select(VideoEvent).where(VideoEvent.idempotency_key == key))
        if existing is None:
            raise
        return update_existing(existing)


STAGES = [
    "probe",
    "extract_frames",
    "transcribe",
    "speaker_attribution",
    "analyze_transcript",
    "definition_learning",
    "multimodal_chunks",
    "build_observation_ledger",
    "strategy_research",
    "learning_orchestration",
    "backtest_validation",
    "auto_self_learning",
]


def _progress(
    session: Any,
    video_id: int,
    status: str,
    stage: str,
    completed: list[str],
    error: str | None = None,
    error_type: str | None = None,
) -> None:
    video = session.get(Video, video_id)
    if video is None:
        raise ValueError(f"Video {video_id} was not found.")

    metadata = dict(video.metadata_json or {})
    state = dict(metadata.get("automatic_processing") or {})
    now = datetime.now(UTC)
    now_iso = now.isoformat()
    metrics = dict(state.get("stage_metrics") or {})
    previous_stage = state.get("stage")
    previous_started = state.get("stage_started_at")
    if previous_started and previous_stage and previous_stage != stage:
        try:
            elapsed_ms = max(
                0.0,
                (now - datetime.fromisoformat(previous_started)).total_seconds() * 1000,
            )
        except (TypeError, ValueError):
            elapsed_ms = None
        previous = dict(metrics.get(previous_stage) or {})
        previous.update(
            {
                "status": "completed",
                "finished_at": now_iso,
                "duration_ms": round(elapsed_ms, 3) if elapsed_ms is not None else None,
            }
        )
        metrics[previous_stage] = previous

    state.update(
        {
            "status": status,
            "stage": stage,
            "stages": STAGES,
            "completed_stages": list(completed),
            "progress_percent": round(100 * len(completed) / len(STAGES)),
            "updated_at": now_iso,
            "error": error,
            "error_type": error_type,
            "stage_metrics": metrics,
        }
    )
    if status == "processing":
        if stage == "probe":
            state["started_at"] = now_iso
            state.pop("finished_at", None)
        else:
            state.setdefault("started_at", now_iso)
        if previous_stage != stage or not previous_started:
            state["stage_started_at"] = now_iso
            metrics[stage] = {
                "status": "running",
                "started_at": now_iso,
                "finished_at": None,
                "duration_ms": None,
            }
    elif status == "failed":
        if previous_started and previous_stage:
            try:
                elapsed_ms = max(
                    0.0,
                    (now - datetime.fromisoformat(previous_started)).total_seconds() * 1000,
                )
            except (TypeError, ValueError):
                elapsed_ms = None
            metrics[previous_stage] = {
                **dict(metrics.get(previous_stage) or {}),
                "status": "failed",
                "finished_at": now_iso,
                "duration_ms": round(elapsed_ms, 3) if elapsed_ms is not None else None,
            }
        state["finished_at"] = now_iso
        state["stage_started_at"] = None
        video.status = "processing_failed"
    state["stage_metrics"] = metrics

    metadata["automatic_processing"] = state
    video.metadata_json = metadata
    session.commit()


def _persist_chunk_state(
    video_id: int,
    chunk_index: int,
    total_chunks: int,
    state: dict,
) -> None:
    factory = get_session_factory()
    with factory() as session:
        video = session.get(Video, video_id)
        if video is None:
            return
        metadata = dict(video.metadata_json or {})
        automatic = dict(metadata.get("automatic_processing") or {})
        progress = dict(automatic.get("chunk_progress") or {})
        progress[str(chunk_index)] = state
        terminal = {"completed", "partial", "failed"}
        completed = sum(item.get("status") in terminal for item in progress.values())
        failed = sum(item.get("status") == "failed" for item in progress.values())
        automatic["chunk_progress"] = progress
        automatic["chunk_summary"] = {
            "total_chunks": total_chunks,
            "completed_chunks": completed,
            "failed_chunks": failed,
            "progress_percent": round(100 * completed / max(total_chunks, 1)),
        }
        metadata["automatic_processing"] = automatic
        video.metadata_json = metadata
        session.commit()


def _zone_memory_context(video_id: int) -> tuple[str, str, str]:
    """Read explicit instrument and calibrated price-axis identity; never infer either."""
    factory = get_session_factory()
    with factory() as session:
        video = session.get(Video, video_id)
        metadata = dict(video.metadata_json or {}) if video is not None else {}
    candidates = [
        metadata,
        metadata.get("chart_calibration") or {},
        metadata.get("chart_pipeline") or {},
        metadata.get("market_context") or {},
    ]
    symbol = ""
    timeframe = ""
    calibration = metadata.get("chart_calibration") or metadata.get("ocr_price_axis_calibration")
    price_scale_signature = ""
    if isinstance(calibration, dict):
        anchors = calibration.get("price_axis_anchors")
        if isinstance(anchors, list) and len(anchors) >= 2:
            try:
                normalized_anchors = sorted(
                    [
                        [round(float(anchor["pixel_y"]), 3), float(anchor["price"])]
                        for anchor in anchors
                        if isinstance(anchor, dict)
                    ]
                )
                valid = (
                    len(normalized_anchors) >= 2
                    and all(
                        math.isfinite(value) for anchor in normalized_anchors for value in anchor
                    )
                    and len({anchor[1] for anchor in normalized_anchors}) >= 2
                )
                calibration_id = str(calibration.get("calibration_id") or "").strip()
                if valid and calibration_id:
                    price_scale_signature = json.dumps(
                        {
                            "calibration_id": calibration_id,
                            "anchors": normalized_anchors,
                            "roi": calibration.get("roi"),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
            except (KeyError, TypeError, ValueError):
                price_scale_signature = ""
    for item in candidates:
        if not isinstance(item, dict):
            continue
        symbol = symbol or str(item.get("symbol") or item.get("instrument") or "")
        timeframe = timeframe or str(item.get("timeframe") or item.get("timeframe_label") or "")
        if not timeframe and item.get("timeframe_seconds"):
            timeframe = f"{item['timeframe_seconds']}s"
    return symbol.strip(), timeframe.strip(), price_scale_signature


def metadata_has_explicit_calibration(metadata_value: Any) -> bool:
    """Preserve caller-supplied calibration over automatically inferred OCR data."""
    metadata = dict(metadata_value or {})
    calibration = metadata.get("chart_calibration")
    return isinstance(calibration, dict) and bool(calibration.get("calibration_id"))


def _process_multimodal_chunk(
    video_id: int,
    chunk_index: int,
    total_chunks: int,
    start_frame: int,
    end_frame: int,
    frame_dir: Any,
    fps: float,
    job_id: int | None = None,
) -> dict[str, Any]:
    factory = get_session_factory()
    storage_root = VideoStorage().root
    stage_name = f"multimodal_chunk_{chunk_index:04d}"
    stage_fingerprint = None
    if job_id is not None:
        frame_artifact_fingerprint = _frame_range_fingerprint(
            storage_root, frame_dir, start_frame, end_frame
        )
        with factory() as session:
            video = session.get(Video, video_id)
            symbol, timeframe, scale_signature = _zone_memory_context(video_id)
            settings = get_settings()
            vision_backend = settings.video_muse_backend.strip().lower()
            vision_model = (
                settings.ollama_vision_model
                if vision_backend == "ollama"
                else settings.openrouter_zone_model
            )
            review_model = (
                settings.ollama_vision_model
                if vision_backend == "ollama"
                else settings.openrouter_muse_model
            )
            stage_fingerprint = fingerprint_for(
                stage_name,
                {
                    "video_sha256": video.sha256 if video else None,
                    "frame_artifact_fingerprint": frame_artifact_fingerprint,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "fps": fps,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "price_scale_signature": scale_signature,
                    "chunk_analysis_version": "multimodal-chunk-v4-dhash-keyframes",
                    "visual_detector_version": "opencv-events-v2",
                    "ocr_calibration_version": "chart-ocr-price-axis-v3",
                    "zone_ai_backend": vision_backend,
                    "zone_model": vision_model,
                    "vision_review_backend": vision_backend,
                    "vision_review_model": review_model,
                    "ollama_base_url": settings.ollama_base_url,
                    "zone_ai_timeout_seconds": settings.video_muse_timeout_seconds,
                    "zone_ai_budget": settings.video_muse_review_max_frames_per_chunk,
                    "chunk_seconds": settings.speech_chunk_seconds,
                },
            )
            should_execute, previous_result = begin_stage(
                session,
                job_id,
                stage_name,
                stage_fingerprint,
                storage_root,
            )
        if not should_execute:
            return previous_result
        with factory() as session:
            prefixes = (
                f"video:{video_id}:visual:{chunk_index}:%",
                f"video:{video_id}:ocr:{chunk_index}:%",
                f"video:{video_id}:zone:{chunk_index}:%",
            )
            session.execute(
                delete(VideoEvent).where(
                    VideoEvent.video_id == video_id,
                    or_(*(VideoEvent.idempotency_key.like(prefix) for prefix in prefixes)),
                )
            )
            session.commit()
    _persist_chunk_state(
        video_id,
        chunk_index,
        total_chunks,
        {"status": "running", "start_frame": start_frame, "end_frame": end_frame},
    )
    errors: list[dict[str, Any]] = []
    visual_events: list[dict[str, Any]] = []
    visual_status = "completed"
    try:
        visual = detect_visual_events(
            frame_dir,
            fps=fps,
            max_frames=max(1, end_frame - start_frame + 1),
            frame_timestamps_ms=load_frame_timestamps(frame_dir),
            start_frame=start_frame,
            end_frame=end_frame,
        )
        visual_events = visual["events"]
        with factory() as session:
            for event_index, item in enumerate(visual_events):
                _upsert_video_event(
                    session,
                    VideoEvent(
                        video_id=video_id,
                        event_type=item["event_type"],
                        timestamp_ms=item["timestamp_ms"],
                        description=item["description"],
                        payload=item["payload"],
                        confidence=None,
                        idempotency_key=f"video:{video_id}:visual:{chunk_index}:{event_index}",
                    ),
                )
            session.commit()
    except Exception as exc:
        visual_status = "failed"
        errors.append({"modality": "visual_events", "error": str(exc)[:400]})

    event_indices = []
    for item in visual_events:
        current_frame = (item.get("payload") or {}).get("current_frame") or ""
        match = re.fullmatch(r"frame_(\d+)\.jpg", str(current_frame))
        if match:
            event_indices.append(int(match.group(1)))
    local_event_indices = [index - start_frame + 1 for index in event_indices]
    selected = select_chart_ocr_frame_indices(
        end_frame - start_frame + 1,
        fps=fps,
        event_frame_indices=local_event_indices,
        interval_seconds=10.0,
        max_frames=100,
    )
    selected_indices = [start_frame + index - 1 for index in selected]
    # Hash every extracted frame once; retain event frames even when their
    # visual hash is similar so detected transitions are never silently lost.
    dedup_records = []
    for frame_index in range(start_frame, end_frame + 1):
        frame_timestamp = load_frame_timestamp(frame_dir, frame_index) or {
            "timestamp_ms": round((frame_index - 1) * 1000 / fps)
        }
        dedup_records.append(
            {
                "frame_index": frame_index,
                "timestamp_ms": int(frame_timestamp["timestamp_ms"]),
                "path": str(frame_dir / f"frame_{frame_index:06d}.jpg"),
            }
        )
    keyframes = select_chart_keyframes(
        dedup_records,
        min_hamming_distance=6,
        max_gap_ms=30_000,
        min_interval_ms=1_500,
    )
    keyframe_indices = {item.frame_index for item in keyframes}
    selected_indices = sorted(
        (set(selected_indices) & keyframe_indices) | set(event_indices)
    )
    if not selected_indices and keyframes:
        selected_indices = [keyframes[0].frame_index]
    market_metadata: dict[str, Any] = {}
    with factory() as session:
        market_video = session.get(Video, video_id)
        if market_video is not None:
            source_metadata = dict(market_video.source.metadata_json or {})
            video_metadata = dict(market_video.metadata_json or {})
            raw_market_context = video_metadata.get("market_context")
            market_context = raw_market_context if isinstance(raw_market_context, dict) else {}
            market_metadata = {
                "recording_started_at": (
                    _market_timestamp_iso(market_context.get("recording_started_at"))
                    or _market_timestamp_iso(video_metadata.get("recording_started_at"))
                    or _market_timestamp_iso(market_video.recorded_at)
                ),
                "upload_published_at": (
                    _market_timestamp_iso(source_metadata.get("release_timestamp"))
                    or _market_timestamp_iso(source_metadata.get("timestamp"))
                    or _market_timestamp_iso(source_metadata.get("published_at"))
                    or _utc_created_at_iso(market_video.source.created_at)
                    or _utc_created_at_iso(market_video.created_at)
                ),
                "exchange_timezone": (
                    market_context.get("exchange_timezone")
                    or video_metadata.get("exchange_timezone")
                    or "UTC"
                ),
                "dealing_range": (
                    market_context.get("dealing_range") or video_metadata.get("dealing_range")
                ),
                "fibonacci_anchors": (
                    market_context.get("fibonacci_anchors")
                    or video_metadata.get("fibonacci_anchors")
                ),
            }
    market_symbol, market_timeframe, _ = _zone_memory_context(video_id)
    market_candle_provider = None
    market_provider_attempted = False
    muse_review_limit = get_settings().video_muse_review_max_frames_per_chunk
    muse_review_indices: set[int] = set()
    if muse_review_limit > 0 and selected_indices:
        sample_count = min(muse_review_limit, len(selected_indices))
        muse_review_indices = {
            selected_indices[round(index * (len(selected_indices) - 1) / max(sample_count - 1, 1))]
            for index in range(sample_count)
        }
    timeframe_seconds_map = {
        "M1": 60,
        "M2": 120,
        "M3": 180,
        "M4": 240,
        "M5": 300,
        "M6": 360,
        "M10": 600,
        "M12": 720,
        "M15": 900,
        "M20": 1200,
        "M30": 1800,
        "H1": 3600,
        "H2": 7200,
        "H3": 10800,
        "H4": 14400,
        "H6": 21600,
        "H8": 28800,
        "H12": 43200,
        "D1": 86400,
        "W1": 604800,
    }
    completed_ocr = 0
    frame_calibrations: dict[int, dict[str, Any]] = {}
    ocr_results: dict[int, dict[str, Any]] = {}
    for frame_index in selected_indices:
        try:
            frame_path = frame_dir / f"frame_{frame_index:06d}.jpg"
            result = analyze_chart_frame(frame_path)
            ocr_results[frame_index] = result
            frame_calibration = result.get("price_axis_calibration")
            if isinstance(frame_calibration, dict):
                frame_calibrations[frame_index] = frame_calibration
            timestamp = load_frame_timestamp(frame_dir, frame_index) or {
                "timestamp_ms": round((frame_index - 1) * 1000 / fps),
                "timestamp_basis": "constant_rate_playback_estimate",
                "pts_mapping_status": "not_available",
                "pts_mapping_delta_ms": None,
            }
            fields = result.get("fields") or {}
            symbols = fields.get("symbols") if isinstance(fields, dict) else []
            timeframes = fields.get("timeframes") if isinstance(fields, dict) else []
            detected_symbol = symbols[0] if isinstance(symbols, list) and len(symbols) == 1 else ""
            symbol = market_symbol or detected_symbol
            timeframe = market_timeframe or (
                timeframes[0] if isinstance(timeframes, list) and len(timeframes) == 1 else ""
            )
            timeframe_seconds = timeframe_seconds_map.get(str(timeframe).upper())
            calibration = result.get("price_axis_calibration") or {}
            calibration_reason = calibration.get("reason")
            if calibration.get("status") == "calibrated_needs_visual_review":
                calibration_reason = "calibration_requires_visual_review"
            if calibration.get("status") == "rejected" and not calibration_reason:
                calibration_reason = "price_axis_calibration_rejected"
            if symbol and timeframe_seconds and not market_provider_attempted:
                market_provider_attempted = True
                try:
                    market_candle_provider = MetaTrader5HistoricalCandleProvider()
                except Exception as provider_error:
                    logger.warning("Historical candle provider unavailable: %s", provider_error)
            if calibration_reason or (symbol and timeframe_seconds):
                try:
                    review = review_frame_evidence(
                        image_path=frame_path,
                        frame_timestamp_ms=int(timestamp["timestamp_ms"]),
                        exchange_timezone=str(market_metadata.get("exchange_timezone") or "UTC"),
                        symbol=symbol,
                        timeframe=str(timeframe).upper(),
                        timeframe_seconds=timeframe_seconds or 60,
                        ocr_candidates=_right_axis_ocr_candidates(result),
                        rejection_reason=str(calibration_reason) if calibration_reason else None,
                        recording_started_at=market_metadata.get("recording_started_at"),
                        upload_published_at=market_metadata.get("upload_published_at"),
                        allow_upload_time_proxy=True,
                        candle_provider=(
                            market_candle_provider if symbol and timeframe_seconds else None
                        ),
                        muse_api_key=get_settings().openrouter_api_key,
                        muse_model=(
                            get_settings().ollama_vision_model
                            if get_settings().video_muse_backend.lower() == "ollama"
                            else get_settings().openrouter_muse_model
                        ),
                        muse_backend=get_settings().video_muse_backend,
                        ollama_base_url=get_settings().ollama_base_url,
                        muse_timeout_seconds=get_settings().video_muse_timeout_seconds,
                        frame_pts_mapping_status=timestamp.get("pts_mapping_status"),
                        allow_muse_review=frame_index in muse_review_indices,
                        analyze_structure=frame_index in muse_review_indices,
                        dealing_range=market_metadata.get("dealing_range"),
                        fibonacci_anchors=market_metadata.get("fibonacci_anchors"),
                    )
                    result["market_evidence_review"] = review
                except Exception as review_error:
                    result["market_evidence_review"] = {
                        "status": "failed",
                        "error": str(review_error)[:400],
                        "ground_truth_created": False,
                    }
            with factory() as session:
                _upsert_video_event(
                    session,
                    VideoEvent(
                        video_id=video_id,
                        event_type="chart_ocr_observation",
                        timestamp_ms=timestamp["timestamp_ms"],
                        description=(
                            result["raw_text"][:1000] or "No readable chart text detected."
                        ),
                        payload={
                            "detector": "tesseract_chart_ocr_v1",
                            "frame_index": frame_index,
                            "chunk_index": chunk_index,
                            **result,
                            **timestamp,
                        },
                        confidence=None,
                        idempotency_key=f"video:{video_id}:ocr:{chunk_index}:{frame_index}",
                    ),
                )
                video = session.get(Video, video_id)
                calibration = result.get("price_axis_calibration") or {}
                if (
                    video is not None
                    and calibration.get("status") == "calibrated_needs_visual_review"
                    and not metadata_has_explicit_calibration(video.metadata_json)
                ):
                    metadata = dict(video.metadata_json or {})
                    metadata["ocr_price_axis_calibration"] = {
                        **calibration,
                        "source_frame_index": frame_index,
                        "source_timestamp_ms": timestamp["timestamp_ms"],
                    }
                    video.metadata_json = metadata
                session.commit()
            completed_ocr += 1
        except Exception as exc:
            errors.append(
                {
                    "modality": "chart_ocr",
                    "frame_index": frame_index,
                    "error": str(exc)[:400],
                }
            )
    if market_candle_provider is not None:
        try:
            market_candle_provider.close()
        except Exception as provider_error:
            logger.warning("Could not close historical candle provider: %s", provider_error)

    # Inspect every frame locally; send only a deterministic bounded sample to
    # the selected vision provider to control latency and Colab resource usage.
    settings = get_settings()
    zone_symbol, zone_timeframe, zone_price_scale_signature = _zone_memory_context(video_id)
    zone_memory_path = VideoStorage().root / "zone_memory" / "registry.json"
    chunk_frame_indices = list(range(start_frame, end_frame + 1))
    ai_budget = settings.video_muse_review_max_frames_per_chunk
    vision_backend = settings.video_muse_backend.strip().lower()
    vision_model = (
        settings.ollama_vision_model
        if vision_backend == "ollama"
        else settings.openrouter_zone_model
    )
    vision_available = vision_backend in {"ollama", "cloud"} or (
        vision_backend == "openrouter" and bool(settings.openrouter_api_key)
    )
    ai_frame_indices = set()
    if chunk_frame_indices and ai_budget > 0 and vision_available:
        # Cloud/vision calls are scheduled only for dHash keyframes. Local
        # geometry inspection below still visits every frame for continuity.
        ai_candidates = sorted(keyframe_indices)
        sample_count = min(ai_budget, len(ai_candidates))
        ai_frame_indices = {
            ai_candidates[
                round(i * (len(ai_candidates) - 1) / max(sample_count - 1, 1))
            ]
            for i in range(sample_count)
        }
    zone_frames: list[dict[str, Any]] = []
    zone_ai_sent = 0
    zone_ai_completed = 0
    zone_ai_failed = 0
    zone_ai_not_sent = 0
    zone_count = 0
    line_candidate_count = 0
    lines_sent_to_ai = 0
    lines_not_sent_to_ai = 0
    zone_events: list[VideoEvent] = []
    drawing_records: list[dict[str, Any]] = []
    prev_frame_chart_sig: Any = None
    cached_zone_result: dict[str, Any] | None = None
    for frame_index in chunk_frame_indices:
        frame_path = frame_dir / f"frame_{frame_index:06d}.jpg"
        try:
            chart_state_change = False
            ocr_result = ocr_results.get(frame_index)
            if ocr_result is None and (
                frame_index in keyframe_indices or cached_zone_result is None
            ):
                ocr_result = analyze_chart_frame(frame_path)
                ocr_results[frame_index] = ocr_result
            is_chart_frame = bool((ocr_result or {}).get("is_chart_frame", True))

            if not is_chart_frame:
                zone_result = analyze_frame_zones(
                    frame_path,
                    model=vision_model,
                    api_key=settings.openrouter_api_key,
                    backend=vision_backend,
                    ollama_base_url=settings.ollama_base_url,
                    timeout_seconds=settings.video_muse_timeout_seconds,
                    allow_ai=False,
                    symbol=zone_symbol,
                    timeframe=zone_timeframe,
                    memory_path=zone_memory_path,
                    price_scale_signature=zone_price_scale_signature,
                    video_id=video_id,
                    frame_index=frame_index,
                    is_chart_frame=False,
                )
            else:
                curr_chart_sig = compute_chart_marking_signature(frame_path)
                chart_state_change = is_new_chart_marking(
                    prev_frame_chart_sig, curr_chart_sig
                )
                prev_frame_chart_sig = curr_chart_sig
                if cached_zone_result is not None and not chart_state_change:
                    zone_result = {
                        **cached_zone_result,
                        "geometry": dict(cached_zone_result.get("geometry") or {}),
                        "zones": [
                            dict(zone) if isinstance(zone, dict) else zone
                            for zone in cached_zone_result.get("zones", [])
                        ],
                        "frame": frame_path.name,
                        "ai_status": "reused_from_chart_state",
                    }
                else:
                    zone_result = analyze_frame_zones(
                        frame_path,
                        model=vision_model,
                        api_key=settings.openrouter_api_key,
                        backend=vision_backend,
                        ollama_base_url=settings.ollama_base_url,
                        timeout_seconds=settings.video_muse_timeout_seconds,
                        allow_ai=frame_index in ai_frame_indices,
                        symbol=zone_symbol,
                        timeframe=zone_timeframe,
                        memory_path=zone_memory_path,
                        price_scale_signature=zone_price_scale_signature,
                        video_id=video_id,
                        frame_index=frame_index,
                        is_chart_frame=True,
                    )
                    if zone_result.get("ai_status") == "sent_and_completed":
                        cached_zone_result = {
                            **zone_result,
                            "geometry": dict(zone_result.get("geometry") or {}),
                            "zones": [
                                dict(zone) if isinstance(zone, dict) else zone
                                for zone in zone_result.get("zones", [])
                            ],
                        }
            frame_calibration = frame_calibrations.get(frame_index)
            if isinstance(frame_calibration, dict) and frame_calibration.get("status") in {
                "calibrated_needs_visual_review",
                "calibrated",
                "verified",
            }:
                geometry = zone_result.get("geometry") or {}
                mapped_lines = []
                for segment in geometry.get("segments", []):
                    if (
                        isinstance(segment, dict)
                        and segment.get("orientation") == "horizontal"
                        and isinstance(segment.get("y1"), (int, float))
                        and isinstance(segment.get("y2"), (int, float))
                    ):
                        y_mid = (segment["y1"] + segment["y2"]) / 2
                        mapped_lines.append(
                            {
                                "geometry": segment,
                                "price_axis_candidate": map_normalized_y_to_price(
                                    frame_calibration, y_mid
                                ),
                            }
                        )
                mapped_zones = []
                for zone in zone_result.get("zones", []):
                    if not isinstance(zone, dict):
                        continue
                    coordinates = zone.get("coordinates")
                    if not isinstance(coordinates, dict):
                        continue
                    y_values = [
                        coordinates.get(key)
                        for key in ("y1", "y2")
                        if isinstance(coordinates.get(key), (int, float))
                        and not isinstance(coordinates.get(key), bool)
                    ]
                    if not y_values:
                        continue
                    mapped = [
                        map_normalized_y_to_price(frame_calibration, value) for value in y_values
                    ]
                    zone["price_axis_candidates"] = mapped
                    zone["price_axis_mapping_status"] = "requires_visual_review"
                    mapped_zones.append(
                        {
                            "zone_name": zone.get("name"),
                            "zone_kind": zone.get("kind"),
                            "price_axis_candidates": mapped,
                            "status": "requires_visual_review",
                        }
                    )
                zone_result["price_axis_mapping"] = {
                    "status": "candidate_mapping_requires_visual_review",
                    "calibration_id": frame_calibration.get("calibration_id"),
                    "horizontal_geometry_candidates": mapped_lines,
                    "zone_candidates": mapped_zones,
                    "candle_data_used_to_calculate_price": False,
                }
            else:
                zone_result["price_axis_mapping"] = {
                    "status": "unavailable",
                    "reason": "frame_price_axis_calibration_missing_or_rejected",
                }
            zone_result["chunk_index"] = chunk_index
            timestamp = load_frame_timestamp(frame_dir, frame_index) or {
                "timestamp_ms": round((frame_index - 1) * 1000 / fps),
                "timestamp_basis": "constant_rate_playback_estimate",
                "pts_mapping_status": "not_available",
                "pts_mapping_delta_ms": None,
            }
            zone_result.update(timestamp)
            # Export only changed chart states that contain detected geometry/zones.
            # This is a review candidate set, not a semantic guarantee that every
            # exported frame contains a user-drawn annotation.
            geometry = zone_result.get("geometry") or {}
            has_drawing_evidence = bool(
                int(geometry.get("candidate_count", 0) or 0) > 0
                or zone_result.get("zones")
            )
            if is_chart_frame and chart_state_change and has_drawing_evidence:
                drawing_dir = frame_dir.parent / "drawing_frames"
                drawing_dir.mkdir(parents=True, exist_ok=True)
                drawing_target = drawing_dir / frame_path.name
                if not drawing_target.exists():
                    shutil.copy2(frame_path, drawing_target)
                drawing_records.append(
                    {
                        "frame_index": frame_index,
                        "frame": drawing_target.name,
                        "timestamp_ms": timestamp.get("timestamp_ms"),
                        "timestamp_basis": timestamp.get("timestamp_basis"),
                        "geometry_candidate_count": int(geometry.get("candidate_count", 0) or 0),
                        "zone_count": len(zone_result.get("zones") or []),
                        "review_status": "candidate_requires_visual_review",
                    }
                )
            zone_frames.append(zone_result)
            line_candidate_count += int(
                (zone_result.get("geometry") or {}).get("candidate_count", 0)
            )
            zone_ai_sent += zone_result["ai_status"] in {"sent_and_completed", "sent_but_failed"}
            zone_ai_completed += zone_result["ai_status"] == "sent_and_completed"
            zone_ai_failed += zone_result["ai_status"] == "sent_but_failed"
            zone_ai_not_sent += zone_result["ai_status"] == "not_sent"
            frame_line_count = int((zone_result.get("geometry") or {}).get("candidate_count", 0))
            if zone_result["ai_status"] in {"sent_and_completed", "sent_but_failed"}:
                lines_sent_to_ai += frame_line_count
            else:
                lines_not_sent_to_ai += frame_line_count
            for zone_index, zone in enumerate(zone_result.get("zones", [])):
                zone_count += 1
                zone_events.append(
                    VideoEvent(
                        video_id=video_id,
                        event_type="chart_zone_observation",
                        timestamp_ms=timestamp["timestamp_ms"],
                        description=str(zone.get("name") or zone.get("kind") or "Chart zone")[
                            :1000
                        ],
                        payload={
                            "frame_index": frame_index,
                            "chunk_index": chunk_index,
                            "zone": zone,
                            "ai_model": zone_result.get("ai_model", vision_model),
                            "ai_provider": zone_result.get("ai_provider"),
                            "chart_context": zone_result.get("chart_context", ""),
                            "uncertain_items": zone_result.get("uncertain_items", []),
                            "geometry_detector": (zone_result.get("geometry") or {}).get(
                                "detector"
                            ),
                            "geometry_candidate_count": (zone_result.get("geometry") or {}).get(
                                "candidate_count", 0
                            ),
                            "price_axis_mapping": zone_result.get("price_axis_mapping", {}),
                            "source": (
                                "zone_memory"
                                if zone_result["ai_status"] == "reused_from_memory"
                                else f"{vision_backend}_vision"
                            ),
                            "interpretation_status": (
                                "reused_prior_ai_observation"
                                if zone_result["ai_status"] == "reused_from_memory"
                                else "unverified_ai_observation"
                            ),
                            "memory_key": zone_result.get("memory_key"),
                            **timestamp,
                        },
                        confidence=zone.get("confidence"),
                        idempotency_key=(
                            f"video:{video_id}:zone:{chunk_index}:{frame_index}:{zone_index}"
                        ),
                    )
                )
        except Exception as exc:
            errors.append(
                {
                    "modality": "chart_zone_geometry",
                    "frame_index": frame_index,
                    "error": str(exc)[:400],
                }
            )
    if zone_events:
        with factory() as session:
            for event in zone_events:
                _upsert_video_event(session, event)
            session.commit()
    zone_summary = {
        "frames_inspected_locally": len(zone_frames),
        "frames_with_line_candidates": sum(
            int((item.get("geometry") or {}).get("candidate_count", 0) > 0) for item in zone_frames
        ),
        "line_candidate_count": line_candidate_count,
        "lines_sent_to_ai": lines_sent_to_ai,
        "lines_not_sent_to_ai": lines_not_sent_to_ai,
        "zones_detected": zone_count,
        "ai_frames_sent": zone_ai_sent,
        "ai_frames_completed": zone_ai_completed,
        "ai_frames_failed": zone_ai_failed,
        "ai_frames_not_sent": zone_ai_not_sent,
        "ai_frames_reused_from_memory": sum(
            item.get("ai_status") == "reused_from_memory" for item in zone_frames
        ),
        "ai_frames_reused_from_chart_state": sum(
            item.get("ai_status") == "reused_from_chart_state" for item in zone_frames
        ),
        "drawing_frame_candidates_exported": len(drawing_records),
        "drawing_frames_path": (frame_dir.parent / "drawing_frames").relative_to(VideoStorage().root).as_posix(),
        "zone_memory_symbol": zone_symbol or None,
        "zone_memory_timeframe": zone_timeframe or None,
        "zone_memory_enabled": bool(zone_symbol and zone_timeframe and zone_price_scale_signature),
        "ai_model": vision_model,
        "ai_backend": vision_backend,
        "ai_budget_per_chunk": ai_budget,
    }
    output_dir = VideoStorage().root / "processed" / f"video_{video_id}" / "zone_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    zone_path = output_dir / f"chunk_{chunk_index:04d}.json"
    write_json_atomic(
        zone_path,
        {
            "video_id": video_id,
            "chunk_index": chunk_index,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "frames": zone_frames,
            "drawing_frame_candidates": drawing_records,
            "summary": zone_summary,
        },
    )

    result = {
        "status": ("completed" if visual_status == "completed" and not errors else "partial"),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "visual_status": visual_status,
        "ocr_status": "partial" if errors else "completed",
        "visual_events": len(visual_events),
        "ocr_frames_selected": len(selected_indices),
        "ocr_frames_completed": completed_ocr,
        "zone_analysis": zone_summary,
        "zone_analysis_path": zone_path.relative_to(VideoStorage().root).as_posix(),
        "errors": errors[:20],
    }
    _persist_chunk_state(video_id, chunk_index, total_chunks, result)
    if job_id is not None and stage_fingerprint is not None:
        with factory() as session:
            complete_stage(
                session,
                job_id,
                stage_name,
                stage_fingerprint,
                storage_root,
                [zone_path],
                result_json=result,
                status="completed" if result["status"] == "completed" else "partial",
            )
    return result


def _frame_range_fingerprint(
    storage_root: Any,
    frame_dir: Any,
    start_frame: int,
    end_frame: int,
) -> str:
    """Fingerprint the exact frame bytes consumed by one resumable chunk."""
    if start_frame < 1 or end_frame < start_frame:
        raise ValueError("Invalid frame range for multimodal fingerprint.")
    frame_paths = [
        frame_dir / f"frame_{frame_index:06d}.jpg"
        for frame_index in range(start_frame, end_frame + 1)
    ]
    records = collect_artifact_records(storage_root, frame_paths)
    return fingerprint_for("multimodal-frame-inputs", {"artifacts": records})


def _build_chunk_ranges(
    frame_count: int,
    fps: float,
    chunk_seconds: int,
) -> list[tuple[int, int, int]]:
    if frame_count < 0 or fps <= 0 or chunk_seconds < 1:
        raise ValueError("Invalid multimodal chunk dimensions.")
    frames_per_chunk = max(1, round(chunk_seconds * fps))
    return [
        (index, start, min(frame_count, start + frames_per_chunk - 1))
        for index, start in enumerate(range(1, frame_count + 1, frames_per_chunk))
    ]


def _run_multimodal_chunks(
    video_id: int,
    frame_dir: Any,
    frame_count: int,
    fps: float,
    job_id: int | None = None,
    worker_limit: int | None = None,
) -> list[dict]:
    settings = get_settings()
    chunks = _build_chunk_ranges(frame_count, fps, settings.speech_chunk_seconds)
    if not chunks:
        return []
    factory = get_session_factory()
    with factory() as session:
        # Remove legacy pre-checkpoint events once; all new events have deterministic keys.
        session.execute(
            delete(VideoEvent).where(
                VideoEvent.video_id == video_id,
                VideoEvent.idempotency_key.is_(None),
                VideoEvent.event_type.in_(
                    {
                        "visual_change_candidate",
                        "scene_change_candidate",
                        "chart_viewport_shift_candidate",
                        "chart_ocr_observation",
                        "chart_zone_observation",
                    }
                ),
            )
        )
        video = session.get(Video, video_id)
        if video is not None:
            metadata = dict(video.metadata_json or {})
            automatic = dict(metadata.get("automatic_processing") or {})
            existing_progress = dict(automatic.get("chunk_progress") or {})
            chunk_progress = {}
            for index, start, end in chunks:
                previous = existing_progress.get(str(index)) or {}
                if (
                    previous.get("start_frame") == start
                    and previous.get("end_frame") == end
                    and previous.get("status") in {"completed", "partial"}
                ):
                    chunk_progress[str(index)] = previous
                else:
                    chunk_progress[str(index)] = {
                        "status": "pending",
                        "start_frame": start,
                        "end_frame": end,
                    }
            completed_count = sum(
                item["status"] in {"completed", "partial"} for item in chunk_progress.values()
            )
            automatic["chunk_progress"] = chunk_progress
            automatic["chunk_summary"] = {
                "total_chunks": len(chunks),
                "completed_chunks": completed_count,
                "failed_chunks": sum(
                    item["status"] == "failed" for item in chunk_progress.values()
                ),
                "progress_percent": round(100 * completed_count / len(chunks)),
            }
            metadata["automatic_processing"] = automatic
            video.metadata_json = metadata
        session.commit()

    results = []
    effective_workers = min(
        worker_limit or settings.video_parallel_workers,
        settings.video_parallel_workers,
        len(chunks),
    )
    with ThreadPoolExecutor(max_workers=max(1, effective_workers)) as pool:
        futures = {
            pool.submit(
                _process_multimodal_chunk,
                video_id,
                index,
                len(chunks),
                start,
                end,
                frame_dir,
                fps,
                job_id,
            ): index
            for index, start, end in chunks
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                start, end = next((s, e) for i, s, e in chunks if i == index)
                failed = {
                    "status": "failed",
                    "start_frame": start,
                    "end_frame": end,
                    "error": str(exc)[:500],
                }
                _persist_chunk_state(video_id, index, len(chunks), failed)
                results.append(failed)
    return sorted(results, key=lambda item: item.get("start_frame", 0))


def process_video_pipeline(video_id: int, job_id: int | None = None) -> None:
    """Run or resume the pipeline using durable, content-verified stage checkpoints."""
    from trading_intelligence.api.routes import (
        analyze_stored_transcript,
        extract_video_frames,
        probe_stored_video,
    )

    factory = get_session_factory()
    storage = VideoStorage()
    completed: list[str] = []
    pipeline_started = perf_counter()
    current_stage: str | None = None
    pipeline_version = "manual-run"
    reanalysis_source_evidence_sha256: str | None = None
    reanalysis_source_archive_path: str | None = None

    if job_id is not None:
        from trading_intelligence.database.models.video_processing_job import VideoProcessingJob

        with factory() as session:
            job = session.get(VideoProcessingJob, job_id)
            if job is None or job.video_id != video_id:
                raise ValueError("Video processing job does not match the requested video.")
            pipeline_version = job.pipeline_version
            if (job.result_json or {}).get("job_kind") == "zone_correction_reanalysis":
                reanalysis_source_evidence_sha256 = (job.result_json or {}).get(
                    "source_evidence_sha256"
                )

    def begin_stage_if_needed(
        stage_name: str, inputs: dict[str, Any]
    ) -> tuple[bool, str, dict[str, Any]]:
        nonlocal current_stage
        current_stage = stage_name
        stage_fingerprint = fingerprint_for(
            stage_name,
            {"pipeline_version": pipeline_version, **inputs},
        )
        if job_id is None:
            return True, stage_fingerprint, {}
        with factory() as stage_session:
            should_execute, previous_result = begin_stage(
                stage_session,
                job_id,
                stage_name,
                stage_fingerprint,
                storage.root,
            )
        return should_execute, stage_fingerprint, previous_result

    def finish_stage(
        stage_name: str,
        stage_fingerprint: str,
        artifact_paths: list[Any],
        result_json: dict[str, Any] | None = None,
        stage_status: str = "completed",
    ) -> None:
        if job_id is None:
            return
        with factory() as stage_session:
            complete_stage(
                stage_session,
                job_id,
                stage_name,
                stage_fingerprint,
                storage.root,
                artifact_paths,
                result_json=result_json,
                status=stage_status,
            )

    try:
        with factory() as session:
            video = session.get(Video, video_id)
            if video is None or not video.storage_uri:
                raise ValueError("Video not found or local media file is missing.")
            state = (video.metadata_json or {}).get("automatic_processing") or {}
            if state.get("status") == "completed_needs_review" and pipeline_version in {
                "video-pipeline-v1",
                "manual-run",
            }:
                return
            source_path = storage.resolve_uri(video.storage_uri)
            if video.sha256 and not storage.verify_integrity(video.storage_uri, video.sha256):
                raise VideoIntegrityError(
                    "Stored original video checksum does not match its ingestion record."
                )
            if reanalysis_source_evidence_sha256 is not None:
                source_evidence_path = (
                    storage.root / "processed" / f"video_{video_id}" / "zone_evidence.json"
                )
                archived_source = archive_zone_evidence(
                    source_evidence_path,
                    source_evidence_path.parent / "versions",
                    expected_sha256=reanalysis_source_evidence_sha256,
                )
                reanalysis_source_archive_path = archived_source.relative_to(
                    storage.root
                ).as_posix()
            storage.ensure_available_space()
            _progress(session, video_id, "processing", "probe", completed)

        should_execute, stage_fingerprint, _previous_result = begin_stage_if_needed(
            "probe",
            {"video_sha256": video.sha256},
        )
        if should_execute:
            with factory() as session:
                probe_result = probe_stored_video(video_id, session)
            finish_stage(
                "probe",
                stage_fingerprint,
                [source_path],
                result_json={"probe": probe_result},
            )
        completed.append("probe")

        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            sampling_plan = plan_frame_sampling(video.duration_ms)
            _progress(session, video_id, "processing", "extract_frames", completed)

        should_execute, stage_fingerprint, _previous_result = begin_stage_if_needed(
            "extract_frames",
            {
                "video_sha256": video.sha256,
                "duration_ms": video.duration_ms,
                "sampling_plan": sampling_plan,
            },
        )
        if should_execute:
            storage.ensure_available_space()
            with factory() as session:
                extract_video_frames(
                    video_id,
                    fps=sampling_plan["fps"],
                    max_frames=sampling_plan["max_frames"],
                    session=session,
                )
            with factory() as session:
                video = session.get(Video, video_id)
                extraction = (video.metadata_json or {}).get("frame_extraction") if video else {}
                frame_dir = (
                    storage.root / str((extraction or {}).get("output_dir") or "")
                ).resolve()
            if not frame_dir.is_dir():
                raise ValueError("Frame extraction did not create its output directory.")
            finish_stage(
                "extract_frames",
                stage_fingerprint,
                [frame_dir],
                result_json={
                    "frame_count": (extraction or {}).get("frame_count", 0),
                    "output_dir": (extraction or {}).get("output_dir"),
                    "fps": (extraction or {}).get("fps"),
                },
            )
        completed.append("extract_frames")

        settings = get_settings()
        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            transcription_language = video.language
            video_sha256 = video.sha256
            extraction = (video.metadata_json or {}).get("frame_extraction") or {}
            frame_count = int(extraction.get("frame_count") or 0)
            fps = float(extraction.get("fps") or 1.0)
            frame_dir = (storage.root / str(extraction.get("output_dir") or "")).resolve()
            if not frame_count or not frame_dir.is_dir():
                raise ValueError("Frame extraction produced no usable frames.")
            frame_records = collect_artifact_records(storage.root, [frame_dir])
            frame_fingerprint = fingerprint_for(
                "frame-artifacts",
                {"artifacts": frame_records},
            )
            zone_symbol, zone_timeframe, zone_scale_signature = _zone_memory_context(video_id)
            _progress(session, video_id, "processing", "parallel_analysis_streams", completed)

        # Start local speech recognition and frame/chart analysis together.
        # Transcript interpretation begins as soon as ASR completes, without
        # waiting for the multimodal frame stream to finish.
        transcribe_should_execute, transcribe_fingerprint, _ = begin_stage_if_needed(
            "transcribe",
            {
                "video_sha256": video_sha256,
                "model_size": settings.speech_model_size,
                "language": transcription_language,
                "device": settings.speech_device,
                "compute_type": settings.speech_compute_type,
                "beam_size": settings.speech_beam_size,
                "cpu_threads": settings.speech_cpu_threads,
                "parallel_workers": settings.speech_parallel_workers,
                "vad_filter": settings.speech_vad_filter,
                "min_available_ram_mb": settings.speech_min_available_ram_mb,
                "chunk_seconds": settings.speech_chunk_seconds,
            },
        )
        multimodal_should_execute, multimodal_fingerprint, multimodal_previous = (
            begin_stage_if_needed(
                "multimodal_chunks",
                {
                    "video_sha256": video_sha256,
                    "frame_artifact_fingerprint": frame_fingerprint,
                    "frame_count": frame_count,
                    "fps": fps,
                    "chunk_seconds": settings.speech_chunk_seconds,
                    "visual_detector": "opencv-events-v2-price-axis-mapping",
                    "ocr_detector": "tesseract-chart-ocr-v2-smc-price-context",
                    "zone_model": (
                        settings.ollama_vision_model
                        if settings.video_muse_backend.lower() == "ollama"
                        else settings.openrouter_zone_model
                    ),
                    "zone_ai_backend": settings.video_muse_backend,
                    "zone_ai_enabled": (
                        settings.video_muse_backend.lower() in {"ollama", "cloud"}
                        or bool(settings.openrouter_api_key)
                    ),
                    "vision_review_backend": settings.video_muse_backend,
                    "vision_review_model": settings.ollama_vision_model
                    if settings.video_muse_backend.lower() == "ollama"
                    else settings.openrouter_muse_model,
                    "vision_review_budget": settings.video_muse_review_max_frames_per_chunk,
                    "ollama_base_url": settings.ollama_base_url,
                    "vision_timeout_seconds": settings.video_muse_timeout_seconds,
                    "market_structure_version": "smc-internal-external-v1",
                    "market_structure_lookback_bars": 200,
                    "symbol": zone_symbol,
                    "timeframe": zone_timeframe,
                    "price_scale_signature": zone_scale_signature,
                },
            )
        )

        def run_transcription() -> Any:
            storage.ensure_available_space()
            with factory() as transcription_session:
                return transcribe_video(
                    video_id,
                    transcription_session,
                    model_size=settings.speech_model_size,
                    language=transcription_language,
                )

        def run_multimodal_analysis() -> list[dict[str, Any]]:
            storage.ensure_available_space()
            return _run_multimodal_chunks(
                video_id,
                frame_dir,
                frame_count,
                fps,
                job_id=job_id,
                worker_limit=settings.video_parallel_workers,
            )

        with ThreadPoolExecutor(max_workers=2) as stream_pool:
            transcription_future = (
                stream_pool.submit(run_transcription) if transcribe_should_execute else None
            )
            multimodal_future = (
                stream_pool.submit(run_multimodal_analysis) if multimodal_should_execute else None
            )
            stream_error: Exception | None = None
            failed_stream_stage: str | None = None

            try:
                current_stage = "transcribe"
                if transcription_future is not None:
                    transcription_future.result()
                    audio_dir = storage.root / "processed" / f"video_{video_id}" / "audio"
                    finish_stage(
                        "transcribe",
                        transcribe_fingerprint,
                        [audio_dir],
                        result_json={"audio_dir": audio_dir.relative_to(storage.root).as_posix()},
                    )
                completed.append("transcribe")

                # Persist a recording-local unknown speaker until real diarization
                # output is supplied. Never infer speaker identity from voice.
                current_stage = "speaker_attribution"
                with factory() as session:
                    video = session.get(Video, video_id)
                    if video is None:
                        raise ValueError(f"Video {video_id} was not found.")
                    transcription = (video.metadata_json or {}).get("transcription") or {}
                    transcript_relative = transcription.get("transcript_path")
                    if not transcript_relative:
                        raise ValueError("Transcription did not produce a transcript path.")
                    transcript_path = (storage.root / transcript_relative).resolve()
                    transcript_records = collect_artifact_records(storage.root, [transcript_path])
                    diarization_path = (
                        storage.root
                        / "processed"
                        / f"video_{video_id}"
                        / "audio"
                        / "speaker_diarization.json"
                    )
                    diarization_records = (
                        collect_artifact_records(storage.root, [diarization_path])
                        if diarization_path.is_file()
                        else []
                    )
                    _progress(session, video_id, "processing", "speaker_attribution", completed)

                speaker_should_execute, speaker_fingerprint, _ = begin_stage_if_needed(
                    "speaker_attribution",
                    {
                        "transcript_sha256": transcript_records[0]["sha256"],
                        "diarization_artifacts": diarization_records,
                        "speaker_identity_version": "speaker-identity-v1",
                    },
                )
                if speaker_should_execute:
                    diarization_document = {}
                    if diarization_path.is_file():
                        diarization_document = json.loads(
                            diarization_path.read_text(encoding="utf-8")
                        )
                    turns = diarization_document.get("turns", [])
                    if not isinstance(turns, list):
                        raise ValueError("Speaker diarization artifact must contain a turns list.")
                    from trading_intelligence.learning.speaker_persistence import (
                        persist_trader_behavior_profile,
                        persist_video_speakers,
                    )

                    with factory() as speaker_session:
                        speaker_result = persist_video_speakers(
                            speaker_session,
                            video_id=video_id,
                            diarization_turns=turns,
                            creator_uri=diarization_document.get("creator_uri"),
                            identity_evidence=diarization_document.get("identity_evidence", []),
                            teaching_observations=diarization_document.get(
                                "teaching_observations", []
                            ),
                            languages=diarization_document.get("languages", []),
                            display_name=diarization_document.get("display_name"),
                        )
                        behavior_segments = diarization_document.get("segments", [])
                        if isinstance(behavior_segments, list) and behavior_segments:
                            behavior_profiles = {}
                            for label, persistent_speaker_id in speaker_result.get(
                                "speaker_id_by_label", {}
                            ).items():
                                selected_segments = [
                                    segment for segment in behavior_segments
                                    if isinstance(segment, dict)
                                    and (
                                        not segment.get("speaker_label")
                                        or segment.get("speaker_label") == label
                                    )
                                    and (
                                        segment.get("behavior_cues")
                                        or segment.get("trading_rules")
                                    )
                                ]
                                if selected_segments:
                                    behavior_profiles[persistent_speaker_id] = (
                                        persist_trader_behavior_profile(
                                            speaker_session,
                                            speaker_id=persistent_speaker_id,
                                            video_analyses=[{
                                                "video_id": str(video_id),
                                                "segments": selected_segments,
                                            }],
                                        )
                                    )
                            speaker_result["trader_behavior_profiles"] = behavior_profiles
                        speaker_session.commit()
                    speaker_result["diarization_artifact"] = (
                        diarization_path.relative_to(storage.root).as_posix()
                        if diarization_path.is_file()
                        else None
                    )
                    finish_stage(
                        "speaker_attribution",
                        speaker_fingerprint,
                        [diarization_path] if diarization_path.is_file() else [transcript_path],
                        result_json=speaker_result,
                        stage_status="completed",
                    )
                completed.append("speaker_attribution")

                # Analyze transcript while the frame stream is still running.
                current_stage = "analyze_transcript"
                with factory() as session:
                    video = session.get(Video, video_id)
                    if video is None:
                        raise ValueError(f"Video {video_id} was not found.")
                    transcription = (video.metadata_json or {}).get("transcription") or {}
                    transcript_relative = transcription.get("transcript_path")
                    if not transcript_relative:
                        raise ValueError("Transcription did not produce a transcript path.")
                    transcript_path = (storage.root / transcript_relative).resolve()
                    transcript_records = collect_artifact_records(storage.root, [transcript_path])
                    _progress(session, video_id, "processing", "analyze_transcript", completed)

                analyze_should_execute, analyze_fingerprint, _ = begin_stage_if_needed(
                    "analyze_transcript",
                    {
                        "transcript_sha256": transcript_records[0]["sha256"],
                        "analyzer_version": "transcript-analysis-v4-full-coverage",
                        "qwen_text_enabled": settings.ollama_text_analysis_enabled,
                        "qwen_text_model": settings.ollama_text_model,
                        "qwen_text_base_url": settings.ollama_base_url,
                        "qwen_text_timeout_seconds": settings.ollama_text_timeout_seconds,
                        "qwen_text_max_segments": settings.ollama_text_max_segments,
                        "qwen_text_max_characters": settings.ollama_text_max_characters,
                        "qwen_text_chunk_segments": settings.ollama_text_chunk_segments,
                        "qwen_text_num_predict": settings.ollama_text_num_predict,
                        "qwen_text_max_retries": settings.ollama_text_max_retries,
                    },
                )
                if analyze_should_execute:
                    with factory() as session:
                        analysis_result = analyze_stored_transcript(video_id, session)
                    with factory() as session:
                        video = session.get(Video, video_id)
                        analysis_meta = (video.metadata_json or {}).get("transcript_analysis") or {}
                        analysis_path = (storage.root / analysis_meta["analysis_path"]).resolve()
                    analysis_document = json.loads(analysis_path.read_text(encoding="utf-8"))
                    qwen_result = {
                        "status": "disabled",
                        "coverage_status": "not_run",
                        "interpretation_status": "research_only_unverified",
                        "hypotheses": [],
                        "source_transcript_modified": False,
                    }
                    if settings.ollama_text_analysis_enabled:
                        try:
                            qwen_result = interpret_transcript_with_ollama(
                                analysis_document.get("segments", []),
                                base_url=settings.ollama_base_url,
                                model=settings.ollama_text_model,
                                timeout_seconds=settings.ollama_text_timeout_seconds,
                                max_segments=settings.ollama_text_max_segments,
                                max_characters=settings.ollama_text_max_characters,
                                chunk_segments=settings.ollama_text_chunk_segments,
                                num_predict=settings.ollama_text_num_predict,
                                max_retries=settings.ollama_text_max_retries,
                                backend=settings.transcript_llm_backend,
                            )
                        except (
                            TranscriptInterpretationUnavailable,
                            OSError,
                            ValueError,
                            TypeError,
                        ) as exc:
                            logger.warning(
                                "Optional Qwen transcript interpretation unavailable: %s", exc
                            )
                            qwen_result = {
                                "status": "unavailable",
                                "coverage_status": "unavailable",
                                "provider": settings.transcript_llm_backend,
                                "model": settings.ollama_text_model if settings.transcript_llm_backend == "ollama" else None,
                                "error": str(exc)[:300],
                                "interpretation_status": "research_only_unverified",
                                "hypotheses": [],
                                "source_transcript_modified": False,
                            }
                    analysis_document["qwen_text_intelligence"] = qwen_result
                    write_json_atomic(analysis_path, analysis_document)
                    with factory() as session:
                        video = session.get(Video, video_id)
                        if video is None:
                            raise ValueError(f"Video {video_id} was not found.")
                        metadata = dict(video.metadata_json or {})
                        metadata["qwen_transcript_intelligence"] = {
                            key: qwen_result.get(key)
                            for key in (
                                "status",
                                "coverage_status",
                                "input_segment_count",
                                "valid_segment_count",
                                "covered_segment_count",
                                "failed_segment_indices",
                                "excluded_input_positions",
                                "chunk_count",
                                "completed_chunk_count",
                                "failed_chunk_count",
                            )
                        }
                        video.metadata_json = metadata
                        session.commit()
                    finish_stage(
                        "analyze_transcript",
                        analyze_fingerprint,
                        [analysis_path],
                        result_json={
                            "analysis_path": analysis_meta["analysis_path"],
                            "segment_count": analysis_result.get("segment_count", 0),
                        },
                    )
                completed.append("analyze_transcript")

                # Extract evidence-backed definition candidates only after transcript analysis.
                current_stage = "definition_learning"
                with factory() as session:
                    video = session.get(Video, video_id)
                    if video is None:
                        raise ValueError(f"Video {video_id} was not found.")
                    definition_meta = (video.metadata_json or {}).get("transcript_analysis") or {}
                    definition_relative = definition_meta.get("analysis_path")
                    if not definition_relative:
                        raise ValueError("Transcript analysis did not produce an analysis path.")
                    definition_analysis_path = (storage.root / definition_relative).resolve()
                    if storage.root not in definition_analysis_path.parents:
                        raise ValueError(
                            "Invalid transcript-analysis path for definition learning."
                        )
                    definition_records = collect_artifact_records(
                        storage.root, [definition_analysis_path]
                    )
                    _progress(session, video_id, "processing", "definition_learning", completed)

                definition_should_execute, definition_fingerprint, definition_previous = (
                    begin_stage_if_needed(
                        "definition_learning",
                        {
                            "analysis_sha256": definition_records[0]["sha256"],
                            "engine_version": "definition-learning-v2",
                        },
                    )
                )
                if definition_should_execute:
                    analysis_for_definitions = json.loads(
                        definition_analysis_path.read_text(encoding="utf-8")
                    )
                    with factory() as session:
                        definition_result = learn_definitions_from_analysis(
                            session,
                            video_id=video_id,
                            analysis_document=analysis_for_definitions,
                        )
                        session.commit()
                        video = session.get(Video, video_id)
                        metadata = dict(video.metadata_json or {})
                        metadata["definition_learning"] = {
                            "status": "research_only_unverified",
                            "candidate_count": definition_result["candidate_count"],
                            "ignored_bare_mentions": definition_result["ignored_bare_mentions"],
                            "artifact_path": (
                                storage.root
                                / "processed"
                                / f"video_{video_id}"
                                / "definition_learning.json"
                            )
                            .relative_to(storage.root)
                            .as_posix(),
                        }
                        video.metadata_json = metadata
                        session.commit()
                    definition_path = (
                        storage.root
                        / "processed"
                        / f"video_{video_id}"
                        / "definition_learning.json"
                    )
                    write_json_atomic(definition_path, definition_result)
                    finish_stage(
                        "definition_learning",
                        definition_fingerprint,
                        [definition_path],
                        result_json={
                            "path": definition_path.relative_to(storage.root).as_posix(),
                            "candidate_count": definition_result["candidate_count"],
                            "ignored_bare_mentions": definition_result["ignored_bare_mentions"],
                            "status": "research_only_unverified",
                        },
                    )
                else:
                    definition_result = definition_previous
                completed.append("definition_learning")
            except Exception as exc:
                stream_error = exc
                failed_stream_stage = current_stage

            # Always checkpoint the frame stream before propagating a transcript
            # failure; otherwise a completed chunk would be repeated on recovery.
            if multimodal_future is not None:
                try:
                    current_stage = "multimodal_chunks"
                    chunk_results = multimodal_future.result()
                    chunk_artifacts = [
                        (storage.root / item["zone_analysis_path"]).resolve()
                        for item in chunk_results
                        if item.get("zone_analysis_path")
                    ]
                    if not chunk_artifacts:
                        chunk_artifacts = [frame_dir]
                    chunk_status = (
                        "partial"
                        if any(item.get("status") != "completed" for item in chunk_results)
                        else "completed"
                    )
                    finish_stage(
                        "multimodal_chunks",
                        multimodal_fingerprint,
                        chunk_artifacts,
                        result_json={"chunk_results": chunk_results},
                        stage_status=chunk_status,
                    )
                except Exception as exc:
                    if job_id is not None:
                        with factory() as stage_session:
                            fail_stage(
                                stage_session,
                                job_id,
                                "multimodal_chunks",
                                str(exc),
                            )
                    if stream_error is None:
                        stream_error = exc
                        failed_stream_stage = "multimodal_chunks"
            else:
                chunk_results = multimodal_previous.get("chunk_results", [])
            completed.append("multimodal_chunks")

            if stream_error is not None:
                current_stage = failed_stream_stage or "parallel_analysis_streams"
                raise stream_error

        ocr_errors = [error for chunk in chunk_results for error in chunk.get("errors", [])]
        failed_chunks = [chunk for chunk in chunk_results if chunk.get("status") != "completed"]

        with factory() as session:
            _progress(session, video_id, "processing", "build_observation_ledger", completed)
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")

            events = list(
                session.scalars(
                    select(VideoEvent)
                    .where(VideoEvent.video_id == video_id)
                    .order_by(VideoEvent.timestamp_ms, VideoEvent.id)
                ).all()
            )
            transcript_meta = (video.metadata_json or {}).get("transcription") or {}
            relative = transcript_meta.get("transcript_path")
            transcript_path = (storage.root / relative).resolve() if relative else None
            transcript_sha = None
            if transcript_path is not None and storage.root in transcript_path.parents:
                transcript_records = collect_artifact_records(storage.root, [transcript_path])
                transcript_sha = transcript_records[0]["sha256"]
            analysis_meta = (video.metadata_json or {}).get("transcript_analysis") or {}
            analysis_relative = analysis_meta.get("analysis_path")
            analysis_path = (
                (storage.root / analysis_relative).resolve()
                if isinstance(analysis_relative, str)
                else None
            )
            analysis_sha = None
            if analysis_path is not None and storage.root in analysis_path.parents:
                if analysis_path.is_file():
                    analysis_records = collect_artifact_records(storage.root, [analysis_path])
                    analysis_sha = analysis_records[0]["sha256"]
            event_fingerprint = fingerprint_for(
                "observation-events",
                {
                    "events": [
                        {
                            "idempotency_key": event.idempotency_key,
                            "event_type": event.event_type,
                            "timestamp_ms": event.timestamp_ms,
                            "payload": event.payload or {},
                        }
                        for event in events
                    ],
                    "transcript_sha256": transcript_sha,
                    "transcript_analysis_sha256": analysis_sha,
                    "zone_evidence_schema": "video_zone_evidence_v1",
                    "speech_visual_fusion_version": "zone-speech-fusion-v1",
                },
            )

        should_execute, stage_fingerprint, previous_result = begin_stage_if_needed(
            "build_observation_ledger",
            {"event_fingerprint": event_fingerprint},
        )
        if should_execute:
            storage.ensure_available_space()
            visual = []
            ocr = []
            for event in events:
                if event.event_type in {"zone_human_review", "market_clock_anchor_verified"}:
                    continue
                item = {
                    "timestamp_ms": event.timestamp_ms,
                    "end_ms": event.end_timestamp_ms,
                    "event_id": event.id,
                    "event_type": event.event_type,
                    "description": event.description,
                    "payload": event.payload or {},
                }
                target = (
                    ocr
                    if event.event_type in {"chart_ocr_observation", "chart_pipeline_observation"}
                    else visual
                )
                target.append(item)

            speech = []
            if (
                transcript_path is not None
                and storage.root in transcript_path.parents
                and transcript_path.is_file()
            ):
                data = json.loads(transcript_path.read_text(encoding="utf-8"))
                speech = [
                    segment for segment in data.get("segments", []) if isinstance(segment, dict)
                ]
            speech_hypotheses = []
            if (
                analysis_path is not None
                and storage.root in analysis_path.parents
                and analysis_path.is_file()
            ):
                analysis_document = json.loads(analysis_path.read_text(encoding="utf-8"))
                qwen_document = analysis_document.get("qwen_text_intelligence") or {}
                speech_hypotheses = [
                    item for item in qwen_document.get("hypotheses", []) if isinstance(item, dict)
                ]

            ledger = build_observation_ledger(
                visual_events=visual,
                ocr_observations=ocr,
                speech_segments=speech,
            )
            revoked_clock_anchor_ids = {
                str((event.payload or {}).get("source_id"))
                for event in events
                if event.event_type == "market_clock_anchor_revoked"
            }
            clock_anchors = [
                {
                    "video_timestamp_ms": event.timestamp_ms,
                    "market_time_utc": (event.payload or {}).get("market_time_utc"),
                    "source_id": (event.payload or {}).get("source_id"),
                    "verified": (event.payload or {}).get("verified") is True,
                }
                for event in events
                if event.event_type == "market_clock_anchor_verified"
                and str((event.payload or {}).get("source_id")) not in revoked_clock_anchor_ids
            ]
            try:
                ledger = enrich_observation_ledger_with_market_clock(
                    ledger,
                    clock_anchors,
                )
            except MarketClockCalibrationError as exc:
                ledger["market_time_mapping"] = "rejected"
                ledger["market_clock_calibration"] = {
                    "status": "rejected",
                    "reason": "invalid_anchor_evidence",
                    "detail": str(exc)[:300],
                    "market_time_verified": False,
                }
                for record in ledger["records"]:
                    record["market_time_status"] = "unresolved"
            output_dir = storage.root / "processed" / f"video_{video_id}"
            path = output_dir / "observation_ledger.json"
            write_json_atomic(path, ledger)

            zone_event_records = [
                {
                    "event_id": event.id,
                    "timestamp_ms": event.timestamp_ms,
                    "payload": event.payload or {},
                }
                for event in events
                if event.event_type == "chart_zone_observation"
            ]
            zone_evidence = build_zone_evidence_document(
                video_id=video_id,
                video_sha256=video_sha256,
                zone_events=zone_event_records,
                frame_dir=frame_dir,
                storage_root=storage.root,
                transcript_segments=speech,
                transcript_hypotheses=speech_hypotheses,
            )
            zone_evidence = attach_human_corrections(
                zone_evidence,
                [
                    {"event_id": item.id, "payload": item.payload or {}}
                    for item in events
                    if item.event_type == "zone_human_review"
                ],
                pipeline_version=pipeline_version,
                source_archive_path=reanalysis_source_archive_path,
            )
            fusion_settings = get_settings()
            if fusion_settings.ollama_text_analysis_enabled and speech_hypotheses:
                zone_evidence = reconcile_zone_speech_evidence(
                    zone_evidence,
                    base_url=fusion_settings.ollama_base_url,
                    model=fusion_settings.ollama_text_model,
                    timeout_seconds=min(fusion_settings.ollama_text_timeout_seconds, 90),
                )
            else:
                zone_evidence["speech_visual_fusion"] = {
                    "status": "not_required",
                    "model": fusion_settings.ollama_text_model,
                    "assessed_zone_count": 0,
                    "unassessed_zone_ids": [],
                    "chunk_count": 0,
                }
            zone_evidence_path = output_dir / "zone_evidence.json"
            write_json_atomic(zone_evidence_path, zone_evidence)
            ledger_result = {
                "path": path.relative_to(storage.root).as_posix(),
                "observation_count": ledger["observation_count"],
                "counts_by_modality": ledger["counts_by_modality"],
                "market_time_mapping": ledger["market_time_mapping"],
                "zone_evidence_path": zone_evidence_path.relative_to(storage.root).as_posix(),
                "zone_evidence_count": zone_evidence["evidence_count"],
                "zone_evidence_schema": zone_evidence["schema_version"],
                "speech_visual_fusion_status": zone_evidence["speech_visual_fusion"]["status"],
                "speech_visual_fusion_assessed_count": zone_evidence["speech_visual_fusion"][
                    "assessed_zone_count"
                ],
            }
            finish_stage(
                "build_observation_ledger",
                stage_fingerprint,
                [path, zone_evidence_path],
                result_json=ledger_result,
            )
        else:
            ledger_result = previous_result

        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            ledger_path = (storage.root / ledger_result["path"]).resolve()
            ledger_data = json.loads(ledger_path.read_text(encoding="utf-8"))
            video_metadata = dict(video.metadata_json or {})
            _progress(session, video_id, "processing", "strategy_research", completed)

        ledger_records = collect_artifact_records(storage.root, [ledger_path])
        should_execute, stage_fingerprint, previous_result = begin_stage_if_needed(
            "strategy_research",
            {
                "ledger_sha256": ledger_records[0]["sha256"],
                "research_version": "video-strategy-research-v2-knowledge",
            },
        )
        if should_execute:
            research_report = build_strategy_research_report(
                ledger_data,
                video_id=video_id,
                video_metadata=video_metadata,
            )
            research_path = (
                storage.root / "processed" / f"video_{video_id}" / "strategy_research.json"
            )
            write_json_atomic(research_path, research_report)
            strategy_result = {
                "path": research_path.relative_to(storage.root).as_posix(),
                "status": research_report["status"],
                "candidate_count": research_report["transcript_analysis"]["candidate_count"],
                "ready_for_backtest": research_report["readiness"]["ready_for_backtest"],
                "gates": research_report["readiness"]["gates"],
            }
            finish_stage(
                "strategy_research",
                stage_fingerprint,
                [research_path],
                result_json=strategy_result,
            )
        else:
            strategy_result = previous_result
        completed.append("strategy_research")

        # Tenth stage: run evidence-first learning only when market time, chart
        # identity and an independent broker candle source are all available.
        learning_result: dict[str, Any] = {
            "status": "blocked",
            "reason": "verified_market_context_required",
            "live_execution_enabled": False,
        }
        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            learning_metadata = dict(video.metadata_json or {})
            transcription_meta = dict(learning_metadata.get("transcription") or {})
            transcript_relative = transcription_meta.get("transcript_path")
            transcript_path = (
                (storage.root / transcript_relative).resolve()
                if isinstance(transcript_relative, str)
                else None
            )
            market_mapping = learning_metadata.get("market_time_mapping")
            if not isinstance(market_mapping, dict):
                market_mapping = ledger_data.get("market_clock_calibration") or {}
            if not isinstance(market_mapping, dict):
                market_mapping = {}
            symbol, timeframe, _scale_signature = _zone_memory_context(video_id)

        transcript_sha = None
        transcript_segments: list[dict[str, Any]] = []
        if (
            transcript_path is not None
            and storage.root in transcript_path.parents
            and transcript_path.is_file()
        ):
            transcript_records = collect_artifact_records(storage.root, [transcript_path])
            transcript_sha = transcript_records[0]["sha256"]
            transcript_document = json.loads(transcript_path.read_text(encoding="utf-8"))
            raw_segments = transcript_document.get("segments", [])
            if isinstance(raw_segments, list):
                transcript_segments = [
                    {
                        "start_sec": item.get("start_sec", item.get("start", 0.0)),
                        "end_sec": item.get("end_sec", item.get("end", item.get("start_sec", 0.0))),
                        "text": item.get("text", ""),
                    }
                    for item in raw_segments
                    if isinstance(item, dict) and isinstance(item.get("text"), str)
                ]

        market_times = [
            _market_timestamp_iso(record.get("market_time_utc"))
            for record in ledger_data.get("records", [])
            if isinstance(record, dict) and record.get("market_time_utc") is not None
        ]
        market_times = [value for value in market_times if value is not None]

        # If no trusted clock mapping exists, optionally calibrate it from explicit
        # frame-derived candle OHLC shapes supplied with video metadata. A match is
        # accepted only when it is high-confidence, unique, and tied to a video frame.
        auto_clock_match: dict[str, Any] | None = None
        if not (
            isinstance(market_mapping, dict)
            and market_mapping.get("market_time_verified") is True
            and market_mapping.get("status") in {"verified", "calibrated"}
        ):
            raw_shapes = (
                learning_metadata.get("video_candle_shapes")
                or learning_metadata.get("chart_candle_shapes")
            )
            raw_hint = (
                learning_metadata.get("detected_chart_date_utc")
                or learning_metadata.get("upload_date_utc")
                or learning_metadata.get("published_at")
            )
            if isinstance(raw_shapes, list) and raw_hint and symbol and timeframe:
                try:
                    hint = datetime.fromisoformat(str(raw_hint).replace("Z", "+00:00"))
                    if hint.tzinfo is None or hint.utcoffset() is None:
                        raise ValueError("Auto clock date hint must include a timezone.")
                    match = find_matching_exness_timestamp(
                        symbol=symbol,
                        timeframe=timeframe,
                        anchor_hint_utc=hint,
                        video_candle_shapes=raw_shapes,
                        lookback_days=14,
                        min_confidence=0.82,
                        min_uniqueness_margin=0.015,
                    )
                    frame_anchor_ms = raw_shapes[-1].get("video_timestamp_ms") if raw_shapes else None
                    if match.matched and match.market_time_utc and isinstance(
                        frame_anchor_ms, int
                    ) and not isinstance(frame_anchor_ms, bool) and frame_anchor_ms >= 0:
                        source_id = (
                            f"exness-auto:{video_id}:{frame_anchor_ms}:"
                            f"{match.broker_symbol}:{timeframe}"
                        )
                        anchor_payload = {
                            "source_id": source_id,
                            "market_time_utc": match.market_time_utc,
                            "verified": True,
                            "verification_method": "unique_exness_candle_shape_match",
                            "broker_symbol": match.broker_symbol,
                            "timeframe": timeframe,
                            "confidence": match.confidence,
                            "second_best_confidence": match.second_best_confidence,
                            "uniqueness_margin": match.uniqueness_margin,
                            "matched_candle_count": len(match.matched_candles),
                        }
                        with factory() as anchor_session:
                            existing_anchor = anchor_session.scalar(
                                select(VideoEvent).where(
                                    VideoEvent.idempotency_key
                                    == f"video:{video_id}:market-clock:{source_id}"
                                )
                            )
                            if existing_anchor is None:
                                _upsert_video_event(
                                    anchor_session,
                                    VideoEvent(
                                        video_id=video_id,
                                        event_type="market_clock_anchor_verified",
                                        timestamp_ms=frame_anchor_ms,
                                        description=(
                                            "Video clock auto-calibrated against a unique "
                                            "Exness MT5 historical candle window."
                                        ),
                                        payload=anchor_payload,
                                        confidence=match.confidence,
                                        idempotency_key=(
                                            f"video:{video_id}:market-clock:{source_id}"
                                        ),
                                    ),
                                )
                            anchor_session.commit()
                        # A single matched frame establishes a verified point anchor,
                        # not a full-video affine clock calibration (which needs >=3 anchors).
                        market_mapping = {
                            "status": "anchor_verified",
                            "market_time_verified": False,
                            "anchor_verified": True,
                            "verification_method": "unique_exness_candle_shape_match",
                            "broker_symbol": match.broker_symbol,
                            "timeframe": timeframe,
                            "market_time_utc": match.market_time_utc,
                            "video_timestamp_ms": frame_anchor_ms,
                            "confidence": match.confidence,
                            "second_best_confidence": match.second_best_confidence,
                            "uniqueness_margin": match.uniqueness_margin,
                        }
                        market_times = [
                            _market_timestamp_iso(
                                candle.get("open_time", candle.get("timestamp"))
                            )
                            for candle in match.matched_candles
                        ]
                        market_times = [value for value in market_times if value is not None]
                        auto_clock_match = {
                            **market_mapping,
                            "status": "anchor_verified",
                            "matched_candles": match.matched_candles,
                        }
                        with factory() as anchor_session:
                            anchor_video = anchor_session.get(Video, video_id)
                            if anchor_video is not None:
                                anchor_metadata = dict(anchor_video.metadata_json or {})
                                anchor_metadata["market_time_mapping"] = market_mapping
                                anchor_metadata["exness_clock_match"] = {
                                    key: value
                                    for key, value in auto_clock_match.items()
                                    if key != "matched_candles"
                                }
                                # Keep broker candles available for downstream review,
                                # but do not mark them as a verified strategy backtest.
                                anchor_metadata["backtest_validation_candidate"] = {
                                    "evidence_status": "provisional",
                                    "source": "exness_mt5_auto_matched",
                                    "candles": match.matched_candles,
                                    "signals": [],
                                    "validated_rule": None,
                                    "review_required": [
                                        "derive_and_review_strategy_signals",
                                        "approve_validated_rule",
                                    ],
                                }
                                anchor_video.metadata_json = anchor_metadata
                                anchor_session.commit()
                    elif match.matched:
                        auto_clock_match = {
                            "status": "blocked",
                            "reason": "matched_window_missing_video_frame_timestamp",
                            "confidence": match.confidence,
                        }
                    else:
                        auto_clock_match = {
                            "status": "blocked",
                            "reason": match.reason,
                            "confidence": match.confidence,
                            "second_best_confidence": match.second_best_confidence,
                            "uniqueness_margin": match.uniqueness_margin,
                        }
                except Exception as exc:
                    logger.warning(
                        "Exness auto clock matching unavailable for video_id=%s: %s",
                        video_id,
                        exc,
                    )
                    auto_clock_match = {
                        "status": "unavailable",
                        "reason": str(exc)[:300],
                    }

        mapping_verified = (
            isinstance(market_mapping, dict)
            and market_mapping.get("market_time_verified") is True
            and market_mapping.get("status") in {"verified", "calibrated"}
        )
        learning_inputs_ready = bool(
            mapping_verified
            and symbol
            and timeframe
            and transcript_sha
            and transcript_segments
            and market_times
        )
        learning_fingerprint = fingerprint_for(
            "learning-orchestration",
            {
                "pipeline_version": pipeline_version,
                "ledger_sha256": ledger_records[0]["sha256"],
                "transcript_sha256": transcript_sha,
                "market_mapping": market_mapping,
                "auto_clock_match": (
                    {
                        key: value
                        for key, value in (auto_clock_match or {}).items()
                        if key != "matched_candles"
                    }
                ),
                "symbol": symbol,
                "timeframe": timeframe,
                "learning_version": "evidence-first-video-learning-v2-bull-bear",
            },
        )
        learning_should_execute = True
        learning_previous: dict[str, Any] = {}
        if job_id is not None:
            with factory() as stage_session:
                learning_should_execute, learning_previous = begin_stage(
                    stage_session,
                    job_id,
                    "learning_orchestration",
                    learning_fingerprint,
                    storage.root,
                )

        learning_path = (
            storage.root / "processed" / f"video_{video_id}" / "learning_orchestration.json"
        )
        if not learning_should_execute:
            learning_result = learning_previous
        elif not learning_inputs_ready:
            learning_result = {
                "status": "blocked",
                "reason": "requires_verified_market_clock_symbol_timeframe_transcript_and_market_timestamps",
                "market_time_verified": bool(mapping_verified),
                "symbol_available": bool(symbol),
                "timeframe_available": bool(timeframe),
                "transcript_available": bool(transcript_sha and transcript_segments),
                "market_timestamps_available": bool(market_times),
                "live_execution_enabled": False,
            }
            write_json_atomic(learning_path, learning_result)
            finish_stage(
                "learning_orchestration",
                learning_fingerprint,
                [learning_path],
                result_json=learning_result,
                stage_status="partial",
            )
        else:
            from trading_intelligence.learning_orchestrator import run_full_video_learning_pipeline
            from trading_intelligence.video.market_data import MetaTrader5HistoricalCandleProvider

            provider = None
            try:
                provider = MetaTrader5HistoricalCandleProvider()
                parsed_times = [
                    datetime.fromisoformat(value.replace("Z", "+00:00")) for value in market_times
                ]
                candles = provider.fetch_candles(
                    symbol=symbol,
                    timeframe=timeframe,
                    start_utc=min(parsed_times),
                    end_utc=max(parsed_times),
                )
                normalized_candles = [
                    {
                        **item,
                        "timestamp": item.get("timestamp", item.get("open_time")),
                    }
                    for item in candles
                    if isinstance(item, dict)
                ]
                if not normalized_candles:
                    learning_result = {
                        "status": "blocked",
                        "reason": "broker_returned_no_historical_candles",
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "live_execution_enabled": False,
                    }
                else:
                    learning_output = run_full_video_learning_pipeline(
                        video_id=video_id,
                        speaker_id=str(
                            learning_metadata.get("speaker_id") or f"unknown_video_{video_id}"
                        ),
                        symbol=symbol,
                        timeframe=timeframe,
                        transcript_segments=transcript_segments,
                        market_candles=normalized_candles,
                        frame_events=[],
                        output_json_path=learning_path,
                    )
                    learning_result = {
                        "status": "completed_needs_review",
                        "summary": learning_output["summary"],
                        "live_execution_enabled": False,
                        "market_data_source": (
                            "exness_mt5_auto_matched"
                            if auto_clock_match and auto_clock_match.get("status") == "anchor_verified"
                            else "configured_mt5_historical_provider"
                        ),
                        "auto_clock_match": (
                            {
                                key: value
                                for key, value in (auto_clock_match or {}).items()
                                if key != "matched_candles"
                            }
                            if auto_clock_match
                            else None
                        ),
                    }
                    # Bull/Bear debate consumes only the same broker OHLC window
                    # admitted by the verified market-clock gate above. The trader
                    # profile is context, never a source of market-direction evidence.
                    learning_result["market_debate"] = run_verified_mt5_debate(
                        normalized_candles,
                        symbol=symbol,
                        timeframe=timeframe,
                        market_time_verified=mapping_verified,
                        trader_profile={
                            "decision_profile": learning_output["summary"].get("decision_profile"),
                            "playbook": learning_output["summary"].get("playbook"),
                        },
                    )
            except Exception as exc:
                logger.warning(
                    "Video learning orchestration unavailable for video_id=%s: %s",
                    video_id,
                    exc,
                )
                learning_result = {
                    "status": "unavailable",
                    "reason": "historical_market_data_or_learning_stage_failed",
                    "error": str(exc)[:400],
                    "live_execution_enabled": False,
                }
            finally:
                if provider is not None:
                    provider.close()
            write_json_atomic(learning_path, learning_result)
            finish_stage(
                "learning_orchestration",
                learning_fingerprint,
                [learning_path],
                result_json=learning_result,
                stage_status=(
                    "completed"
                    if learning_result["status"] == "completed_needs_review"
                    else "partial"
                ),
            )
        completed.append("learning_orchestration")

        # Eleventh stage: run backtesting only from an explicitly verified,
        # human-reviewed input payload. Missing evidence is preserved as a blocked
        # result instead of inventing candles or strategy rules.
        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            backtest_metadata = dict(video.metadata_json or {})

        backtest_input = backtest_metadata.get("backtest_validation_input")
        profile_snapshot = backtest_input.get("trader_behavior_profile") if isinstance(backtest_input, dict) else None
        profile_speaker_id = (backtest_input.get("speaker_id") or backtest_input.get("trader_id")) if isinstance(backtest_input, dict) else None
        if not isinstance(profile_snapshot, dict) and profile_speaker_id:
            from trading_intelligence.database.models.speaker import SpeakerProfile
            with factory() as session:
                stored_speaker = session.get(SpeakerProfile, str(profile_speaker_id))
                if stored_speaker is not None:
                    profile_snapshot = dict(stored_speaker.trader_behavior_profile or {})
        with factory() as session:
            _progress(session, video_id, "processing", "backtest_validation", completed)
        backtest_should_execute, backtest_fingerprint, backtest_previous = begin_stage_if_needed(
            "backtest_validation",
            {
                "pipeline_version": pipeline_version,
                "backtest_validation_input": backtest_input,
                "trader_behavior_profile": profile_snapshot,
                "backtest_validation_version": "verified-ohlc-walk-forward-v2-profile",
            },
        )
        backtest_path = (
            storage.root / "processed" / f"video_{video_id}" / "backtest_validation.json"
        )
        if not backtest_should_execute:
            backtest_result = backtest_previous
        else:
            backtest_result: dict[str, Any] = {
                "status": "blocked_missing_verified_inputs",
                "reason": (
                    "Requires evidence_status=verified, an explicit validated strategy rule "
                    "payload, verified broker OHLC candles, and verified signals."
                ),
                "live_execution_enabled": False,
                "paper_trading_enabled": False,
            }
            if (
                isinstance(backtest_input, dict)
                and backtest_input.get("evidence_status") == "verified"
            ):
                candles = backtest_input.get("candles")
                signals = backtest_input.get("signals")
                if (
                    isinstance(candles, list)
                    and candles
                    and isinstance(signals, list)
                    and isinstance(backtest_input.get("validated_rule"), dict)
                ):
                    try:
                        folds = backtest_input.get("folds", 3)
                        quantity = backtest_input.get("quantity", 1.0)
                        cost_scenarios = backtest_input.get(
                            "cost_scenarios",
                            [
                                {
                                    "name": "zero_cost",
                                    "spread_bps": 0.0,
                                    "slippage_bps": 0.0,
                                    "commission_bps": 0.0,
                                }
                            ],
                        )
                        comparison_rule = dict(backtest_input["validated_rule"])
                        if isinstance(profile_snapshot, dict) and profile_snapshot:
                            comparison_rule = compile_profile_to_backtest_rule(
                                profile_snapshot, comparison_rule
                            )
                        comparison_rule.setdefault("allowed_sessions", [])
                        comparison_rule.setdefault("behavioral_guardrails", {})
                        behavior_comparison = compare_raw_vs_guardrailed_backtest(
                            candles,
                            signals,
                            comparison_rule,
                            lambda run_candles, run_signals, _rule: run_ohlc_research_backtest(
                                run_candles,
                                run_signals,
                                quantity=quantity,
                                spread_bps=backtest_input.get("spread_bps", 0.0),
                                slippage_bps=backtest_input.get("slippage_bps", 0.0),
                                commission_bps=backtest_input.get("commission_bps", 0.0),
                            ),
                        )
                        full_report = run_ohlc_research_backtest(
                            candles,
                            signals,
                            quantity=quantity,
                            spread_bps=backtest_input.get("spread_bps", 0.0),
                            slippage_bps=backtest_input.get("slippage_bps", 0.0),
                            commission_bps=backtest_input.get("commission_bps", 0.0),
                        )
                        walk_forward_report = walk_forward_research_evaluation(
                            candles,
                            signals,
                            folds=folds,
                            quantity=quantity,
                            spread_bps=backtest_input.get("spread_bps", 0.0),
                            slippage_bps=backtest_input.get("slippage_bps", 0.0),
                            commission_bps=backtest_input.get("commission_bps", 0.0),
                        )
                        cost_report = evaluate_cost_sensitivity(
                            candles,
                            signals,
                            scenarios=cost_scenarios,
                            quantity=quantity,
                        )
                        backtest_result = {
                            "status": "completed_needs_review",
                            "validated_rule": backtest_input["validated_rule"],
                            "full_sample": full_report,
                            "raw_vs_guardrailed_behavior": behavior_comparison,
                            "walk_forward": walk_forward_report,
                            "cost_sensitivity": cost_report,
                            "live_execution_enabled": False,
                            "paper_trading_enabled": False,
                        }
                    except (ValueError, TypeError) as exc:
                        backtest_result = {
                            "status": "blocked_invalid_verified_input",
                            "reason": str(exc),
                            "live_execution_enabled": False,
                            "paper_trading_enabled": False,
                        }
                else:
                    backtest_result["reason"] = (
                        "Verified payload must contain candles, signals, "
                        "and a validated_rule object."
                    )
            write_json_atomic(backtest_path, backtest_result)
            backtest_stage_status = (
                "completed"
                if backtest_result.get("status") == "completed_needs_review"
                else "partial"
            )
            finish_stage(
                "backtest_validation",
                backtest_fingerprint,
                [backtest_path],
                result_json=backtest_result,
                stage_status=backtest_stage_status,
            )
        completed.append("backtest_validation")

        # Self-learning is gated by explicit verified chart and shadow-backtest evidence.
        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            video_metadata = dict(video.metadata_json or {})

        learning_input = video_metadata.get("auto_self_learning_input")
        with factory() as session:
            _progress(session, video_id, "processing", "auto_self_learning", completed)
        self_learning_should_execute, self_learning_fingerprint, self_learning_previous = (
            begin_stage_if_needed(
                "auto_self_learning",
                {
                    "pipeline_version": pipeline_version,
                    "learning_input": learning_input,
                    "self_learning_version": "verified-cross-video-learning-v1",
                },
            )
        )
        self_learning_path = (
            storage.root / "processed" / f"video_{video_id}" / "auto_self_learning.json"
        )
        if not self_learning_should_execute:
            self_learning_result = self_learning_previous
        else:
            self_learning_result: dict[str, Any] = {
                "status": "blocked_missing_verified_inputs",
                "live_execution_enabled": False,
                "reason": "Requires verified chart reconciliation and verified shadow-backtest evidence.",
            }
            if (
                isinstance(learning_input, dict)
                and learning_input.get("evidence_status") == "verified"
            ):
                backtest_data = learning_input.get("backtest")
                reconciliation = learning_input.get("reconciliation")
                candidates = learning_input.get("candidate_rules")
                speaker_id = learning_input.get("speaker_id")
                if (
                    isinstance(backtest_data, dict)
                    and backtest_data.get("status") == "shadow_backtest_verified"
                    and isinstance(reconciliation, dict)
                    and reconciliation.get("status") == "verified"
                    and isinstance(candidates, list)
                    and isinstance(speaker_id, str)
                    and speaker_id.strip()
                ):
                    raw_knowledge = video_metadata.get("auto_self_learning_knowledge") or {}
                    existing_knowledge: dict[str, LearnedRuleRecord] = {}
                    if isinstance(raw_knowledge, dict):
                        for key, value in raw_knowledge.items():
                            if not isinstance(value, dict):
                                continue
                            try:
                                existing_knowledge[key] = LearnedRuleRecord(**value)
                            except (TypeError, ValueError):
                                logger.warning("Ignoring malformed learned rule record: %s", key)
                    report, updated_knowledge = run_auto_self_learning_step(
                        video_id=video_id,
                        speaker_id=speaker_id,
                        candidate_rules=candidates,
                        reconciliation_correct=int(reconciliation.get("correct", 0)),
                        reconciliation_total=int(reconciliation.get("total", 0)),
                        backtest=BacktestSummary(
                            total_trades=int(backtest_data.get("total_trades", 0)),
                            win_rate=float(backtest_data.get("win_rate", 0)),
                            profit_factor=float(backtest_data.get("profit_factor", 0)),
                            max_drawdown=float(backtest_data.get("max_drawdown", 1)),
                        ),
                        existing_knowledge=existing_knowledge,
                    )
                    self_learning_result = {
                        **asdict(report),
                        "status": "completed",
                        "knowledge": {
                            key: asdict(value) for key, value in updated_knowledge.items()
                        },
                    }
                else:
                    self_learning_result["reason"] = (
                        "Verified evidence payload is incomplete or lacks verified sub-statuses."
                    )
            self_learning_stage_status = (
                "completed" if self_learning_result.get("status") == "completed" else "partial"
            )
            write_json_atomic(self_learning_path, self_learning_result)
            finish_stage(
                "auto_self_learning",
                self_learning_fingerprint,
                [self_learning_path],
                result_json=self_learning_result,
                stage_status=self_learning_stage_status,
            )
        completed.append("auto_self_learning")

        post_mortem_summary: dict[str, Any] = {"status": "skipped"}
        try:
            from trading_intelligence.learning.trade_post_mortem import (
                extract_hinglish_trade_decisions,
                save_post_mortem_report,
            )

            pm_decisions = extract_hinglish_trade_decisions(
                transcript_segments,
                symbol=symbol,
                timeframe=timeframe,
            )
            pm_path = storage.root / "processed" / f"video_{video_id}" / "trade_post_mortem.json"
            save_post_mortem_report(pm_decisions, [], pm_path)
            try:
                sr_path = storage.root / "processed" / f"video_{video_id}" / "strategy_research.json"
                if sr_path.exists():
                    sr_data = json.loads(sr_path.read_text(encoding="utf-8"))
                    cands = (sr_data.get("transcript_analysis") or {}).get("trade_event_candidates") or []
                    snippets = [
                        f"[{c.get('start_ms', 0)/1000:.0f}s] {' '.join(c.get('evidence_text') or [])[:350]}"
                        for c in cands[:25]
                        if " ".join(c.get("evidence_text") or []).strip()
                    ]
                    if snippets:
                        from trading_intelligence.core.free_llm_router import FreeLLMRouter

                        llm_prompt = (
                            "Extract EVERY distinct moment where the trader explains why they TOOK a trade (trade_taken), "
                            "SKIPPED/waited (trade_skipped), or LOST/SL hit (loss_review). "
                            'Return ONLY valid JSON: {"decisions": [{"timestamp_sec": number, "decision_type": '
                            '"trade_taken|trade_skipped|loss_review", "trader_reason": string, "concepts": [string]}]}.\n\n'
                            + "\n".join(snippets)
                        )
                        llm_resp = FreeLLMRouter(mode="text", temperature=0.1, timeout_seconds=60.0).chat_completion(
                            [{"role": "user", "content": llm_prompt}]
                        )
                        raw_llm = (llm_resp.get("content") or llm_resp.get("text") or "").strip()
                        if raw_llm.startswith("```"):
                            raw_llm = raw_llm.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                        if raw_llm:
                            llm_out = storage.root / "processed" / f"video_{video_id}" / "trade_post_mortem_llm.json"
                            llm_out.write_text(
                                json.dumps(json.loads(raw_llm), indent=2, ensure_ascii=False),
                                encoding="utf-8",
                            )
            except Exception as llm_exc:
                logger.warning("LLM post-mortem extraction skipped for video %s: %s", video_id, llm_exc)
            post_mortem_summary = {
                "status": "completed",
                "path": pm_path.relative_to(storage.root).as_posix(),
                "decision_counts": {
                    "trade_taken": sum(1 for d in pm_decisions if d.decision_type == "trade_taken"),
                    "trade_skipped": sum(1 for d in pm_decisions if d.decision_type == "trade_skipped"),
                    "loss_review": sum(1 for d in pm_decisions if d.decision_type == "loss_review"),
                },
            }
        except Exception as exc:
            logger.warning("Post-mortem extraction failed for video %s: %s", video_id, exc)
            post_mortem_summary = {"status": "failed", "reason": str(exc)}

        finished_at = datetime.now(UTC)
        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            metadata = dict(video.metadata_json or {})
            metadata["observation_ledger"] = {
                "status": "completed",
                **ledger_result,
            }
            metadata["zone_evidence"] = {
                "status": "pending_human_review",
                "path": ledger_result.get("zone_evidence_path"),
                "evidence_count": ledger_result.get("zone_evidence_count", 0),
                "schema_version": ledger_result.get("zone_evidence_schema"),
                "speech_visual_fusion_status": ledger_result.get(
                    "speech_visual_fusion_status", "not_required"
                ),
                "speech_visual_fusion_assessed_count": ledger_result.get(
                    "speech_visual_fusion_assessed_count", 0
                ),
                "ground_truth": False,
            }
            metadata["strategy_research"] = {
                "status": "research_only",
                **strategy_result,
            }
            metadata["learning_orchestration"] = learning_result
            metadata["trade_post_mortem"] = post_mortem_summary
            metadata["backtest_validation"] = {
                "path": backtest_path.relative_to(storage.root).as_posix(),
                "status": backtest_result.get("status"),
                "live_execution_enabled": False,
                "paper_trading_enabled": False,
            }
            if isinstance(learning_result, dict):
                learning_summary = learning_result.get("summary")
                if isinstance(learning_summary, dict):
                    metadata["trader_thinking"] = {
                        "status": learning_result.get("status"),
                        "speaker_id": learning_summary.get("speaker_id"),
                        "playbook": learning_summary.get("playbook"),
                        "decision_profile": learning_summary.get("decision_profile"),
                        "transcript_rule_count": len(
                            learning_summary.get("transcript_rules") or []
                        ),
                        "live_execution_enabled": False,
                    }
            metadata["auto_self_learning"] = {
                "path": self_learning_path.relative_to(storage.root).as_posix(),
                "status": self_learning_result.get("status"),
                "live_execution_enabled": False,
                "promoted_rule_ids": self_learning_result.get("promoted_rule_ids", []),
                "contradictions": self_learning_result.get("contradictions", []),
            }
            if isinstance(self_learning_result.get("knowledge"), dict):
                metadata["auto_self_learning_knowledge"] = self_learning_result["knowledge"]
            qwen_quality = dict(metadata.get("qwen_transcript_intelligence") or {})
            transcript_coverage_incomplete = qwen_quality.get("status") in {
                "partial",
                "unavailable",
            } or qwen_quality.get("coverage_status") in {"partial", "unavailable"}
            fusion_status = ledger_result.get("speech_visual_fusion_status", "not_required")
            speech_visual_fusion_incomplete = fusion_status in {"partial", "unavailable"}
            processing_state = dict(metadata.get("automatic_processing") or {})
            stage_metrics = dict(processing_state.get("stage_metrics") or {})
            active_started = processing_state.get("stage_started_at")
            if active_started:
                try:
                    active_duration = max(
                        0.0,
                        (finished_at - datetime.fromisoformat(active_started)).total_seconds()
                        * 1000,
                    )
                except (TypeError, ValueError):
                    active_duration = None
                stage_metrics["auto_self_learning"] = {
                    "status": "completed",
                    "started_at": active_started,
                    "finished_at": finished_at.isoformat(),
                    "duration_ms": (
                        round(active_duration, 3) if active_duration is not None else None
                    ),
                }
            metadata["automatic_processing"] = {
                **processing_state,
                "status": "completed_needs_review",
                "stage": "completed",
                "stages": STAGES,
                "completed_stages": STAGES,
                "progress_percent": 100,
                "stage_metrics": stage_metrics,
                "stage_started_at": None,
                "total_processing_ms": round((perf_counter() - pipeline_started) * 1000, 3),
                "ocr_errors": ocr_errors,
                "multimodal_chunks": chunk_results,
                "chunk_quality_status": "partial" if failed_chunks else "completed",
                "quality_status": (
                    "partial"
                    if (
                        ocr_errors
                        or transcript_coverage_incomplete
                        or speech_visual_fusion_incomplete
                    )
                    else "completed"
                ),
                "transcript_coverage_status": qwen_quality.get("coverage_status", "not_run"),
                "speech_visual_fusion_status": fusion_status,
                "updated_at": finished_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "next_required": [
                    "review_strategy_research_candidates",
                    "review_learning_orchestration_candidates",
                    "establish_verified_chart_market_time_and_timezone",
                    "reconcile_chart_candles_against_MT5_history",
                    "validate_strategy_rules_before_backtesting",
                ],
                "downstream_gates": strategy_result.get("gates", {}),
            }
            video.metadata_json = metadata
            video.status = "needs_review"
            session.commit()
    except Exception as exc:
        logger.exception("Automatic video processing failed for video_id=%s", video_id)
        if job_id is not None and current_stage is not None:
            try:
                with factory() as session:
                    fail_stage(session, job_id, current_stage, str(exc))
            except Exception:
                logger.exception("Could not persist failed stage checkpoint.")
        try:
            with factory() as session:
                _progress(
                    session,
                    video_id,
                    "failed",
                    "failed",
                    completed,
                    str(exc)[:1000],
                    error_type=type(exc).__name__,
                )
        except Exception:
            logger.exception("Could not persist video processing failure state.")
