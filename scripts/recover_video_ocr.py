"""Recover chart OCR and downstream research artifacts without rerunning video/ASR stages.

Run from the project root:
    python scripts/recover_video_ocr.py --video-id 3
Use --dry-run to inspect the selected frame count before OCR starts.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from trading_intelligence.database.models.video import Video, VideoEvent
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.video.chart_vision import analyze_chart_frame
from trading_intelligence.video.frame_timeline import load_frame_timestamp
from trading_intelligence.video.observation_ledger import build_observation_ledger
from trading_intelligence.video.sampling import select_chart_ocr_frame_indices
from trading_intelligence.video.stage_checkpoints import write_json_atomic
from trading_intelligence.video.storage import VideoStorage
from trading_intelligence.video.strategy_research import build_strategy_research_report
from trading_intelligence.video.zone_candidates import detect_horizontal_zone_candidates


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _upsert_ocr_event(session: Any, video_id: int, frame_index: int, observation: dict) -> None:
    key = f"video:{video_id}:ocr_recovery:{frame_index}"
    event = session.scalar(select(VideoEvent).where(VideoEvent.idempotency_key == key))
    if event is None:
        event = VideoEvent(
            video_id=video_id,
            event_type="chart_ocr_observation",
            timestamp_ms=observation["timestamp_ms"],
            description=observation.get("raw_text", "")[:1000]
            or "No readable chart text detected.",
            payload=observation,
            confidence=None,
            idempotency_key=key,
        )
        session.add(event)
    else:
        event.timestamp_ms = observation["timestamp_ms"]
        event.description = observation.get("raw_text", "")[:1000] or (
            "No readable chart text detected."
        )
        event.payload = observation


def recover_video_ocr(video_id: int, *, max_frames: int = 800, dry_run: bool = False) -> dict:
    if video_id < 1:
        raise ValueError("video_id must be positive.")
    if max_frames < 1 or max_frames > 5000:
        raise ValueError("max_frames must be between 1 and 5000.")

    storage = VideoStorage()
    factory = get_session_factory()
    with factory() as session:
        video = session.get(Video, video_id)
        if video is None:
            raise ValueError(f"Video {video_id} was not found.")
        metadata = dict(video.metadata_json or {})
        extraction = dict(metadata.get("frame_extraction") or {})
        transcription = dict(metadata.get("transcription") or {})
        frame_dir = (storage.root / str(extraction.get("output_dir") or "")).resolve()
        transcript_path = (storage.root / str(transcription.get("transcript_path") or "")).resolve()
        if not frame_dir.is_dir():
            raise FileNotFoundError(f"Frame directory not found: {frame_dir}")
        if not transcript_path.is_file():
            raise FileNotFoundError(f"Transcript artifact not found: {transcript_path}")
        if storage.root.resolve() not in frame_dir.parents:
            raise ValueError("Frame directory escapes configured video storage.")
        if storage.root.resolve() not in transcript_path.parents:
            raise ValueError("Transcript path escapes configured video storage.")

        frame_count = int(extraction.get("frame_count") or 0)
        fps = float(extraction.get("fps") or 0)
        if frame_count < 1 or fps <= 0:
            raise ValueError("Stored frame_count/fps metadata is invalid.")

        visual_rows = list(
            session.scalars(
                select(VideoEvent)
                .where(
                    VideoEvent.video_id == video_id,
                    VideoEvent.event_type.in_(
                        [
                            "visual_change_candidate",
                            "scene_change_candidate",
                            "chart_viewport_shift_candidate",
                        ]
                    ),
                )
                .order_by(VideoEvent.timestamp_ms)
            ).all()
        )
        event_frame_indices = []
        visual_events = []
        for row in visual_rows:
            payload = dict(row.payload or {})
            frame_name = payload.get("current_frame") or payload.get("frame")
            if isinstance(frame_name, str) and frame_name.startswith("frame_"):
                try:
                    event_frame_indices.append(int(frame_name.removeprefix("frame_").split(".")[0]))
                except ValueError:
                    pass
            visual_events.append(
                {
                    "event_id": str(row.id),
                    "timestamp_ms": row.timestamp_ms,
                    "end_ms": row.end_timestamp_ms,
                    "event_type": row.event_type,
                    "description": row.description,
                    "payload": payload,
                }
            )

    selected = select_chart_ocr_frame_indices(
        frame_count,
        fps=fps,
        event_frame_indices=event_frame_indices,
        interval_seconds=10.0,
        max_frames=max_frames,
    )
    summary = {
        "video_id": video_id,
        "frame_count_available": frame_count,
        "fps": fps,
        "selected_frame_count": len(selected),
        "max_frames": max_frames,
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    transcript = _load_json(transcript_path)
    speech_segments = transcript.get("segments") or []
    if not isinstance(speech_segments, list):
        raise ValueError("Transcript artifact has no valid segments list.")

    ocr_observations = []
    failures = []
    zone_detection_failures = []
    for frame_index in selected:
        frame_path = frame_dir / f"frame_{frame_index:06d}.jpg"
        if not frame_path.is_file():
            failures.append({"frame_index": frame_index, "error": "frame file missing"})
            continue
        try:
            result = analyze_chart_frame(frame_path)
            try:
                result["zone_detection"] = detect_horizontal_zone_candidates(frame_path)
            except Exception as zone_exc:
                result["zone_detection"] = {
                    "status": "failed",
                    "candidate_count": 0,
                    "candidates": [],
                }
                zone_detection_failures.append(
                    {"frame_index": frame_index, "error": str(zone_exc)[:500]}
                )
            timestamp = load_frame_timestamp(frame_dir, frame_index) or {
                "timestamp_ms": round((frame_index - 1) * 1000 / fps),
                "timestamp_basis": "constant_rate_playback_estimate",
                "pts_mapping_status": "not_available",
                "pts_mapping_delta_ms": None,
            }
            observation = {
                **result,
                "frame_index": frame_index,
                **timestamp,
                "recovery_version": "ocr_recovery_v1",
            }
            ocr_observations.append(observation)
        except Exception as exc:
            failures.append({"frame_index": frame_index, "error": str(exc)[:500]})

    with factory() as session:
        for observation in ocr_observations:
            _upsert_ocr_event(session, video_id, observation["frame_index"], observation)
        session.commit()

        video = session.get(Video, video_id)
        if video is None:
            raise ValueError(f"Video {video_id} disappeared during OCR recovery.")
        current_metadata = dict(video.metadata_json or {})
        current_transcription = dict(current_metadata.get("transcription") or {})
        current_transcript_path = (
            storage.root / str(current_transcription.get("transcript_path") or "")
        ).resolve()
        transcript_data = _load_json(current_transcript_path)

        visual_rows = list(
            session.scalars(
                select(VideoEvent)
                .where(
                    VideoEvent.video_id == video_id,
                    VideoEvent.event_type.in_(
                        [
                            "visual_change_candidate",
                            "scene_change_candidate",
                            "chart_viewport_shift_candidate",
                        ]
                    ),
                )
                .order_by(VideoEvent.timestamp_ms)
            ).all()
        )
        ocr_rows = list(
            session.scalars(
                select(VideoEvent)
                .where(
                    VideoEvent.video_id == video_id,
                    VideoEvent.event_type == "chart_ocr_observation",
                )
                .order_by(VideoEvent.timestamp_ms)
            ).all()
        )
        visuals = [
            {
                "event_id": str(row.id),
                "timestamp_ms": row.timestamp_ms,
                "end_ms": row.end_timestamp_ms,
                "event_type": row.event_type,
                "description": row.description,
                "payload": dict(row.payload or {}),
            }
            for row in visual_rows
        ]
        ocr_items = [
            {
                **dict(row.payload or {}),
                "timestamp_ms": row.timestamp_ms,
                "event_id": str(row.id),
            }
            for row in ocr_rows
        ]
        ledger = build_observation_ledger(
            visual_events=visuals,
            ocr_observations=ocr_items,
            speech_segments=transcript_data.get("segments") or [],
        )
        output_dir = storage.root / "processed" / f"video_{video_id}"
        ledger_path = output_dir / "observation_ledger.json"
        backup_path = output_dir / "observation_ledger.pre_ocr_recovery.json"
        if ledger_path.is_file() and not backup_path.exists():
            shutil.copy2(ledger_path, backup_path)
        write_json_atomic(ledger_path, ledger)
        report = build_strategy_research_report(
            ledger,
            video_id=video_id,
            video_metadata=current_metadata,
        )
        zone_candidates = [
            {
                "frame_index": item.get("frame_index"),
                "timestamp_ms": item.get("timestamp_ms"),
                **candidate,
            }
            for item in ocr_items
            for candidate in ((item.get("zone_detection") or {}).get("candidates") or [])
        ]
        probable_gridlines = [
            {
                "frame_index": item.get("frame_index"),
                "timestamp_ms": item.get("timestamp_ms"),
                **candidate,
            }
            for item in ocr_items
            for candidate in ((item.get("zone_detection") or {}).get("probable_gridlines") or [])
        ]
        zone_summary = {
            "schema_version": "video_zone_candidates_v1",
            "video_id": video_id,
            "status": "research_only",
            "frames_analyzed": len(ocr_items),
            "candidate_count": len(zone_candidates),
            "candidates": zone_candidates,
            "probable_gridline_count": len(probable_gridlines),
            "probable_gridlines": probable_gridlines,
            "dashed_like_group_count": sum(
                int((item.get("zone_detection") or {}).get("dashed_like_group_count") or 0)
                for item in ocr_items
            ),
            "detection_failures": zone_detection_failures[:100],
            "interpretation_status": "unverified_cv_candidates",
            "note": (
                "Candidates may include irregular gridlines or UI separators; "
                "regularly spaced runs are separated as probable gridlines. "
                "Neither list contains verified support/resistance zones."
            ),
        }
        zone_summary_path = output_dir / "zone_detection.json"
        write_json_atomic(zone_summary_path, zone_summary)
        report["chart_evidence"]["horizontal_level_candidate_count"] = len(zone_candidates)
        report["chart_evidence"]["probable_gridline_pattern_count"] = len(probable_gridlines)
        report["chart_evidence"]["dashed_like_group_count"] = zone_summary[
            "dashed_like_group_count"
        ]
        report["chart_evidence"]["zone_detection_status"] = "research_only_unverified"
        report_path = output_dir / "strategy_research.json"
        write_json_atomic(report_path, report)

        recovery = {
            **summary,
            "status": "completed" if not failures else "partial",
            "ocr_success_count": len(ocr_observations),
            "ocr_failure_count": len(failures),
            "ocr_failures": failures[:100],
            "observation_ledger_path": ledger_path.relative_to(storage.root).as_posix(),
            "strategy_research_path": report_path.relative_to(storage.root).as_posix(),
            "zone_detection_path": zone_summary_path.relative_to(storage.root).as_posix(),
            "zone_candidate_count": len(zone_candidates),
            "probable_gridline_count": len(probable_gridlines),
            "dashed_like_group_count": zone_summary["dashed_like_group_count"],
            "zone_detection_failure_count": len(zone_detection_failures),
            "completed_at": datetime.now(UTC).isoformat(),
        }
        current_metadata["ocr_recovery"] = recovery
        current_metadata["observation_ledger"] = {
            "status": "completed" if not failures else "partial",
            "path": recovery["observation_ledger_path"],
            "observation_count": ledger["observation_count"],
            "counts_by_modality": ledger["counts_by_modality"],
            "market_time_mapping": "not_established",
        }
        current_metadata["zone_detection"] = {
            "status": "research_only_unverified",
            "path": recovery["zone_detection_path"],
            "frames_analyzed": len(ocr_items),
            "candidate_count": len(zone_candidates),
            "probable_gridline_count": len(probable_gridlines),
            "dashed_like_group_count": zone_summary["dashed_like_group_count"],
        }
        current_metadata["strategy_research"] = {
            "status": "research_only",
            "path": recovery["strategy_research_path"],
        }
        video.metadata_json = current_metadata
        session.commit()

    return recovery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", type=int, required=True)
    parser.add_argument("--max-frames", type=int, default=800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            recover_video_ocr(args.video_id, max_frames=args.max_frames, dry_run=args.dry_run),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
