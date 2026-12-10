"""Local background orchestration for automatic video analysis."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from sqlalchemy import select

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.video import Video, VideoEvent
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.video.latency import summarize_durations
from trading_intelligence.video.observation_ledger import build_observation_ledger
from trading_intelligence.video.sampling import (
    plan_frame_sampling,
    select_chart_ocr_frame_indices,
)
from trading_intelligence.video.storage import VideoStorage
from trading_intelligence.video.transcription import transcribe_video

logger = logging.getLogger(__name__)
STAGES = [
    "probe",
    "extract_frames",
    "transcribe",
    "analyze_transcript",
    "detect_visual_events",
    "chart_ocr",
    "build_observation_ledger",
]


def _progress(
    session: Any,
    video_id: int,
    status: str,
    stage: str,
    completed: list[str],
    error: str | None = None,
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


def process_video_pipeline(video_id: int) -> None:
    """Run media-analysis stages; broker reconciliation remains an explicit gate."""
    from trading_intelligence.api.routes import (
        analyze_stored_transcript,
        analyze_video_chart_frame,
        detect_video_events,
        extract_video_frames,
        probe_stored_video,
    )

    factory = get_session_factory()
    completed: list[str] = []
    pipeline_started = perf_counter()
    ocr_durations_ms: list[float] = []
    try:
        with factory() as session:
            video = session.get(Video, video_id)
            if video is None or not video.storage_uri:
                raise ValueError("Video not found or local media file is missing.")
            state = (video.metadata_json or {}).get("automatic_processing") or {}
            if state.get("status") == "processing":
                return
            _progress(session, video_id, "processing", "probe", completed)

        with factory() as session:
            probe_stored_video(video_id, session)
        completed.append("probe")

        with factory() as session:
            video = session.get(Video, video_id)
            if video is None:
                raise ValueError(f"Video {video_id} was not found.")
            sampling_plan = plan_frame_sampling(video.duration_ms)
            _progress(session, video_id, "processing", "extract_frames", completed)
            extract_video_frames(
                video_id,
                fps=sampling_plan["fps"],
                max_frames=sampling_plan["max_frames"],
                session=session,
            )
        completed.append("extract_frames")

        with factory() as session:
            _progress(session, video_id, "processing", "transcribe", completed)
            transcribe_video(
                video_id,
                session,
                model_size=get_settings().speech_model_size,
            )
        completed.append("transcribe")

        with factory() as session:
            _progress(session, video_id, "processing", "analyze_transcript", completed)
            analyze_stored_transcript(video_id, session)
        completed.append("analyze_transcript")

        with factory() as session:
            _progress(session, video_id, "processing", "detect_visual_events", completed)
            detect_video_events(video_id, max_frames=5000, session=session)
        completed.append("detect_visual_events")

        with factory() as session:
            _progress(session, video_id, "processing", "chart_ocr", completed)
            video = session.get(Video, video_id)
            extraction = (video.metadata_json or {}).get("frame_extraction") if video else {}
            frame_count = int((extraction or {}).get("frame_count") or 0)
            fps = float((extraction or {}).get("fps") or 1.0)
            visual_events = list(
                session.scalars(
                    select(VideoEvent).where(
                        VideoEvent.video_id == video_id,
                        VideoEvent.event_type.in_(
                            (
                                "visual_change_candidate",
                                "scene_change_candidate",
                                "chart_viewport_shift_candidate",
                            )
                        ),
                    )
                ).all()
            )
            event_frame_indices = []
            for event in visual_events:
                current_frame = (event.payload or {}).get("current_frame")
                match = re.fullmatch(r"frame_(\d+)\.jpg", str(current_frame or ""))
                if match:
                    event_frame_indices.append(int(match.group(1)))
            selected_frame_indices = select_chart_ocr_frame_indices(
                frame_count,
                fps=fps,
                event_frame_indices=event_frame_indices,
                interval_seconds=10.0,
                max_frames=800,
            )

        ocr_errors: list[dict[str, Any]] = []
        for frame_index in selected_frame_indices:
            frame_started = perf_counter()
            try:
                with factory() as session:
                    analyze_video_chart_frame(video_id, frame_index, session)
            except Exception as exc:
                ocr_errors.append({"frame_index": frame_index, "error": str(exc)[:500]})
                if len(ocr_errors) >= 5:
                    break
            finally:
                ocr_durations_ms.append((perf_counter() - frame_started) * 1000)
        completed.append("chart_ocr")
        with factory() as session:
            video = session.get(Video, video_id)
            if video is not None:
                metadata = dict(video.metadata_json or {})
                state = dict(metadata.get("automatic_processing") or {})
                state["ocr_frame_latency"] = summarize_durations(ocr_durations_ms)
                state["ocr_frame_latency"]["requested_frames"] = frame_count
                state["ocr_frame_latency"]["selected_frames"] = len(selected_frame_indices)
                state["ocr_frame_latency"]["selection_interval_seconds"] = 10.0
                state["ocr_frame_latency"]["selection_policy"] = "regular_plus_visual_events"
                state["ocr_frame_latency"]["failed_frames"] = len(ocr_errors)
                state["ocr_frame_latency"]["processed_frames"] = len(ocr_durations_ms)
                state["ocr_frame_latency"]["quality_status"] = (
                    "partial" if ocr_errors else "completed"
                )
                video.metadata_json = metadata
                session.commit()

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
            visual = []
            ocr = []
            for event in events:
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

            storage = VideoStorage()
            transcript_meta = (video.metadata_json or {}).get("transcription") or {}
            speech = []
            relative = transcript_meta.get("transcript_path")
            if relative:
                transcript_path = (storage.root / relative).resolve()
                if storage.root in transcript_path.parents and transcript_path.is_file():
                    data = json.loads(transcript_path.read_text(encoding="utf-8"))
                    speech = [
                        segment for segment in data.get("segments", []) if isinstance(segment, dict)
                    ]

            ledger = build_observation_ledger(
                visual_events=visual,
                ocr_observations=ocr,
                speech_segments=speech,
            )
            output_dir = storage.root / "processed" / f"video_{video_id}"
            output_dir.mkdir(parents=True, exist_ok=True)
            path = output_dir / "observation_ledger.json"
            temporary_path = path.with_suffix(".json.tmp")
            temporary_path.write_text(
                json.dumps(ledger, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(path)

            metadata = dict(video.metadata_json or {})
            metadata["observation_ledger"] = {
                "status": "completed",
                "path": path.relative_to(storage.root).as_posix(),
                "observation_count": ledger["observation_count"],
                "counts_by_modality": ledger["counts_by_modality"],
                "market_time_mapping": "not_established",
            }
            finished_at = datetime.now(UTC)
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
                stage_metrics["build_observation_ledger"] = {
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
                "quality_status": "partial" if ocr_errors else "completed",
                "updated_at": finished_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "next_required": [
                    "establish_chart_market_time_and_timezone",
                    "match_chart_candles_against_MT5_history",
                    "verify_trade_evidence_before_strategy_learning",
                ],
                "downstream_gates": {
                    "market_time_mapping": "blocked_missing_verified_chart_time",
                    "mt5_reconciliation": "blocked_missing_broker_history",
                    "strategy_research": "blocked_until_market_reconciliation",
                    "backtest": "blocked_until_validated_strategy_rules",
                    "paper_trading": "disabled",
                    "live_execution": "disabled",
                },
            }
            video.metadata_json = metadata
            video.status = "needs_review"
            session.commit()
    except Exception as exc:
        logger.exception("Automatic video processing failed for video_id=%s", video_id)
        try:
            with factory() as session:
                _progress(session, video_id, "failed", "failed", completed, str(exc)[:1000])
        except Exception:
            logger.exception("Could not persist video processing failure state.")
