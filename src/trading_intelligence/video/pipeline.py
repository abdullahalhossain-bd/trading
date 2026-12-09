"""Local background orchestration for automatic video analysis."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.video import Video, VideoEvent
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.video.observation_ledger import build_observation_ledger
from trading_intelligence.video.sampling import plan_frame_sampling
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
    state.update(
        {
            "status": status,
            "stage": stage,
            "stages": STAGES,
            "completed_stages": list(completed),
            "progress_percent": round(100 * len(completed) / len(STAGES)),
            "updated_at": datetime.now(UTC).isoformat(),
            "error": error,
        }
    )
    if status == "processing" and stage == "probe":
        state["started_at"] = datetime.now(UTC).isoformat()
        state.pop("finished_at", None)
    elif status == "processing":
        state.setdefault("started_at", datetime.now(UTC).isoformat())
    if status in {"failed", "completed_needs_review"}:
        state["finished_at"] = datetime.now(UTC).isoformat()

    metadata["automatic_processing"] = state
    video.metadata_json = metadata
    session.commit()


def process_video_pipeline(video_id: int) -> None:
    """Run implemented stages; market matching remains a review milestone."""
    from trading_intelligence.api.routes import (
        analyze_stored_transcript,
        analyze_video_chart_frame,
        detect_video_events,
        extract_video_frames,
        probe_stored_video,
    )

    factory = get_session_factory()
    completed: list[str] = []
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

        ocr_errors: list[dict[str, Any]] = []
        for frame_index in range(1, frame_count + 1):
            try:
                with factory() as session:
                    analyze_video_chart_frame(video_id, frame_index, session)
            except Exception as exc:
                ocr_errors.append({"frame_index": frame_index, "error": str(exc)[:500]})
                if len(ocr_errors) >= 5:
                    break
        completed.append("chart_ocr")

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
                (ocr if event.event_type == "chart_ocr_observation" else visual).append(item)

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
            metadata["automatic_processing"] = {
                "status": "completed_needs_review",
                "stage": "completed",
                "stages": STAGES,
                "completed_stages": STAGES,
                "progress_percent": 100,
                "ocr_errors": ocr_errors,
                "updated_at": datetime.now(UTC).isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "next_required": [
                    "establish_chart_market_time_and_timezone",
                    "match_chart_candles_against_MT5_history",
                    "verify_trade_evidence_before_strategy_learning",
                ],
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
