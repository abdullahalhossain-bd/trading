"""Targeted recovery for chart-zone frames deferred or failed by the vision backend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from trading_intelligence.core.settings import get_settings
from trading_intelligence.database.models.video import Video, VideoEvent
from trading_intelligence.database.session import get_session_factory
from trading_intelligence.video.pipeline import (
    _persist_chunk_state,
    _upsert_video_event,
    _zone_memory_context,
)
from trading_intelligence.video.stage_checkpoints import write_json_atomic
from trading_intelligence.video.storage import VideoStorage
from trading_intelligence.video.zone_intelligence import (
    analyze_frame_zones,
    check_ollama_model,
)


def retry_deferred_zone_analysis(video_id: int) -> dict[str, Any]:
    """Retry only previously deferred/failed AI samples, reusing saved local geometry."""
    settings = get_settings()
    backend = settings.video_muse_backend.strip().lower()
    if backend != "ollama":
        return {
            "status": "unsupported_backend",
            "backend": backend,
            "retried_frames": 0,
        }

    health = check_ollama_model(
        settings.ollama_base_url,
        settings.ollama_vision_model,
        timeout_seconds=settings.ollama_healthcheck_timeout_seconds,
    )
    if not health.get("available"):
        return {
            "status": "unavailable",
            "backend_health": health,
            "retried_frames": 0,
        }

    storage = VideoStorage()
    video_dir = storage.root / "processed" / f"video_{video_id}"
    frame_dir = video_dir / "frames"
    analysis_dir = video_dir / "zone_analysis"
    if not frame_dir.is_dir() or not analysis_dir.is_dir():
        return {
            "status": "not_found",
            "video_id": video_id,
            "retried_frames": 0,
        }

    symbol, timeframe, price_scale_signature = _zone_memory_context(video_id)
    memory_path = storage.root / "zone_memory" / "registry.json"
    chunk_paths = sorted(analysis_dir.glob("chunk_*.json"))
    total_retried = 0
    total_succeeded = 0
    total_failed = 0
    total_deferred = 0
    total_reused = 0
    total_chunks = len(chunk_paths)

    for chunk_path in chunk_paths:
        try:
            document = json.loads(chunk_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        frames = document.get("frames")
        if not isinstance(frames, list):
            continue
        chunk_index = int(document.get("chunk_index", 0))
        changed = False
        chunk_retry_succeeded = 0
        chunk_retry_failed = 0
        chunk_retry_deferred = 0
        chunk_retry_reused = 0
        zone_events: list[VideoEvent] = []

        for frame in frames:
            if not isinstance(frame, dict) or frame.get("ai_status") not in {
                "deferred",
                "sent_but_failed",
            }:
                continue
            frame_name = str(frame.get("frame") or "")
            frame_path = frame_dir / frame_name
            if not frame_path.is_file():
                continue
            try:
                frame_index = int(Path(frame_name).stem.removeprefix("frame_"))
            except ValueError:
                continue

            previous_context = {
                key: frame[key]
                for key in ("chunk_index", "timestamp_ms", "timestamp_basis",
                            "pts_mapping_status", "pts_mapping_delta_ms", "price_axis_mapping")
                if key in frame
            }
            recovered = analyze_frame_zones(
                frame_path,
                model=settings.ollama_vision_model,
                api_key="",
                backend="ollama",
                ollama_base_url=settings.ollama_base_url,
                timeout_seconds=settings.video_muse_timeout_seconds,
                max_retries=settings.ollama_vision_max_retries,
                ollama_status=health,
                allow_ai=True,
                symbol=symbol,
                timeframe=timeframe,
                memory_path=memory_path,
                video_id=video_id,
                frame_index=frame_index,
                price_scale_signature=price_scale_signature,
                geometry=frame.get("geometry"),
            )
            frame.update(recovered)
            frame.update(previous_context)
            frame["ai_recovery_attempts"] = int(frame.get("ai_recovery_attempts", 0)) + 1
            total_retried += 1
            changed = True
            if frame.get("ai_status") == "sent_and_completed":
                chunk_retry_succeeded += 1
            elif frame.get("ai_status") == "reused_from_memory":
                chunk_retry_reused += 1
            elif frame.get("ai_status") == "sent_but_failed":
                chunk_retry_failed += 1
            elif frame.get("ai_status") == "deferred":
                chunk_retry_deferred += 1

            timestamp_ms = int(frame.get("timestamp_ms") or 0)
            for zone_index, zone in enumerate(frame.get("zones", [])):
                if not isinstance(zone, dict):
                    continue
                zone_events.append(
                    VideoEvent(
                        video_id=video_id,
                        event_type="chart_zone_observation",
                        timestamp_ms=timestamp_ms,
                        description=str(
                            zone.get("name") or zone.get("kind") or "Chart zone"
                        )[:1000],
                        payload={
                            "frame_index": frame_index,
                            "chunk_index": chunk_index,
                            "zone": zone,
                            "ai_model": frame.get("ai_model", settings.ollama_vision_model),
                            "ai_provider": frame.get("ai_provider"),
                            "chart_context": frame.get("chart_context", ""),
                            "uncertain_items": frame.get("uncertain_items", []),
                            "geometry_detector": (frame.get("geometry") or {}).get("detector"),
                            "geometry_candidate_count": (frame.get("geometry") or {}).get(
                                "candidate_count", 0
                            ),
                            "price_axis_mapping": frame.get("price_axis_mapping", {}),
                            "source": (
                                "zone_memory"
                                if frame.get("ai_status") == "reused_from_memory"
                                else "ollama_vision"
                            ),
                            "interpretation_status": (
                                "reused_prior_ai_observation"
                                if frame.get("ai_status") == "reused_from_memory"
                                else "unverified_ai_observation"
                            ),
                            "memory_key": frame.get("memory_key"),
                            **previous_context,
                        },
                        confidence=zone.get("confidence"),
                        idempotency_key=(
                            f"video:{video_id}:zone:{chunk_index}:{frame_index}:{zone_index}"
                        ),
                    )
                )

        if not changed:
            continue
        if zone_events:
            factory = get_session_factory()
            with factory() as session:
                for event in zone_events:
                    _upsert_video_event(session, event)
                session.commit()

        statuses = [
            str(frame.get("ai_status") or "")
            for frame in frames
            if isinstance(frame, dict)
        ]
        ai_sent = sum(status in {"sent_and_completed", "sent_but_failed"} for status in statuses)
        ai_completed = statuses.count("sent_and_completed")
        ai_failed = statuses.count("sent_but_failed")
        ai_deferred = statuses.count("deferred")
        ai_reused = statuses.count("reused_from_memory")
        ai_not_sent = statuses.count("not_sent") + ai_deferred
        summary = dict(document.get("summary") or {})
        line_candidate_total = sum(
            int((frame.get("geometry") or {}).get("candidate_count", 0))
            for frame in frames
            if isinstance(frame, dict)
        )
        lines_sent = sum(
            int((frame.get("geometry") or {}).get("candidate_count", 0))
            for frame in frames
            if isinstance(frame, dict)
            and frame.get("ai_status") in {"sent_and_completed", "sent_but_failed"}
        )
        summary.update(
            {
                "frames_with_line_candidates": sum(
                    bool((frame.get("geometry") or {}).get("candidate_count", 0))
                    for frame in frames
                    if isinstance(frame, dict)
                ),
                "line_candidate_count": line_candidate_total,
                "lines_sent_to_ai": lines_sent,
                "lines_not_sent_to_ai": line_candidate_total - lines_sent,
                "zones_detected": sum(
                    len(frame.get("zones", []))
                    for frame in frames
                    if isinstance(frame, dict) and isinstance(frame.get("zones"), list)
                ),
                "ai_frames_sent": ai_sent,
                "ai_frames_completed": ai_completed,
                "ai_frames_failed": ai_failed,
                "ai_frames_deferred": ai_deferred,
                "ai_frames_retryable": ai_failed + ai_deferred,
                "ai_frames_not_sent": ai_not_sent,
                "ai_frames_reused_from_memory": ai_reused,
                "ai_backend_health": health,
            }
        )
        document["summary"] = summary
        write_json_atomic(chunk_path, document)

        total_succeeded += chunk_retry_succeeded
        total_failed += chunk_retry_failed
        total_deferred += chunk_retry_deferred
        total_reused += chunk_retry_reused
        chunk_status = "partial" if ai_failed or ai_deferred else "completed"
        factory = get_session_factory()
        with factory() as session:
            video = session.get(Video, video_id)
            automatic = {}
            if video is not None:
                automatic = dict((video.metadata_json or {}).get("automatic_processing") or {})
            progress = dict(automatic.get("chunk_progress") or {})
            previous_state = dict(progress.get(str(chunk_index)) or {})
        _persist_chunk_state(
            video_id,
            chunk_index,
            total_chunks,
            {
                **previous_state,
                "status": chunk_status,
                "start_frame": document.get("start_frame"),
                "end_frame": document.get("end_frame"),
                "zone_analysis": summary,
                "zone_analysis_path": chunk_path.relative_to(storage.root).as_posix(),
            },
        )

    result = {
        "status": "partial" if total_failed or total_deferred else "completed",
        "video_id": video_id,
        "retried_frames": total_retried,
        "successful_frames": total_succeeded,
        "failed_frames": total_failed,
        "deferred_frames": total_deferred,
        "reused_from_memory": total_reused,
    }
    factory = get_session_factory()
    with factory() as session:
        video = session.get(Video, video_id)
        if video is not None:
            metadata = dict(video.metadata_json or {})
            metadata["zone_analysis_recovery"] = result
            video.metadata_json = metadata
            session.commit()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(retry_deferred_zone_analysis(args.video_id), indent=2))


if __name__ == "__main__":
    main()
