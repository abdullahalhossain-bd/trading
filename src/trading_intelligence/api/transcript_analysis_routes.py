from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models import Video
from trading_intelligence.database.models.video import VideoEvent
from trading_intelligence.database.session import get_db
from trading_intelligence.video.storage import VideoStorage
from trading_intelligence.video.trade_evidence import (
    VISUAL_EVIDENCE_TYPES,
    build_trade_evidence_timeline,
)

router = APIRouter(prefix="/api/v1", tags=["transcript-analysis"])


@router.get("/videos/{video_id}/transcript-analysis")
def get_transcript_analysis(
    video_id: int,
    include_segments: bool = Query(default=False),
    include_trade_events: bool = Query(default=False),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    session: Session = Depends(get_db),
) -> dict:
    """Return compact transcript-analysis summary, with optional paginated segments."""
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    analysis_meta = (video.metadata_json or {}).get("transcript_analysis") or {}
    relative_path = analysis_meta.get("analysis_path")
    if not relative_path:
        raise HTTPException(
            status_code=409,
            detail="Analyze the transcript before requesting its analysis.",
        )

    storage = VideoStorage()
    analysis_path = (storage.root / relative_path).resolve()
    if storage.root not in analysis_path.parents or analysis_path == storage.root:
        raise HTTPException(status_code=422, detail="Invalid transcript-analysis path.")
    if not analysis_path.is_file():
        raise HTTPException(status_code=404, detail="Transcript analysis file was not found.")

    try:
        result = json.loads(analysis_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Transcript analysis is unreadable.") from exc

    segments = result.get("segments", [])
    total = len(segments) if isinstance(segments, list) else 0
    response = {
        "video_id": video.id,
        "analyzer": result.get("analyzer"),
        "source_preserved": result.get("source_preserved", True),
        "source_language": result.get("source_language", video.language),
        "segment_count": result.get("segment_count", total),
        "review_required_segment_count": result.get("review_required_segment_count", 0),
        "terminology_counts": result.get("terminology_counts", {}),
        "trade_event_candidate_count": result.get("trade_event_candidate_count", 0),
        "limitations": result.get("limitations", []),
        "qwen_text_intelligence": result.get(
            "qwen_text_intelligence",
            {
                "status": "not_configured",
                "interpretation_status": "research_only_unverified",
                "hypotheses": [],
            },
        ),
        "segments_included": False,
    }

    if include_trade_events:
        response["trade_event_candidates"] = result.get("trade_event_candidates", [])

    if include_segments:
        start = (page - 1) * page_size
        response.update(
            {
                "segments_included": True,
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total_segments": total,
                    "total_pages": (total + page_size - 1) // page_size,
                },
                "segments": segments[start : start + page_size],
            }
        )

    return response


@router.get("/videos/{video_id}/trade-evidence-timeline")
def get_trade_evidence_timeline(
    video_id: int,
    matching_window_ms: int = Query(default=15_000, ge=0, le=120_000),
    session: Session = Depends(get_db),
) -> dict:
    """Link transcript trade candidates with nearby persisted visual observations."""
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    analysis_meta = (video.metadata_json or {}).get("transcript_analysis") or {}
    relative_path = analysis_meta.get("analysis_path")
    if not relative_path:
        raise HTTPException(
            status_code=409,
            detail="Analyze the transcript before requesting trade evidence.",
        )

    storage = VideoStorage()
    analysis_path = (storage.root / relative_path).resolve()
    if storage.root not in analysis_path.parents or analysis_path == storage.root:
        raise HTTPException(status_code=422, detail="Invalid transcript-analysis path.")
    if not analysis_path.is_file():
        raise HTTPException(status_code=404, detail="Transcript analysis file was not found.")

    try:
        result = json.loads(analysis_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Transcript analysis is unreadable.") from exc

    candidates = result.get("trade_event_candidates", [])
    if not isinstance(candidates, list):
        raise HTTPException(status_code=422, detail="Trade event candidates must be a list.")

    valid_times = [
        (item.get("start_ms"), item.get("end_ms"))
        for item in candidates
        if isinstance(item, dict)
        and isinstance(item.get("start_ms"), int)
        and isinstance(item.get("end_ms"), int)
        and item["start_ms"] >= 0
        and item["end_ms"] >= item["start_ms"]
    ]
    events = []
    if valid_times:
        earliest = min(start for start, _ in valid_times) - matching_window_ms
        latest = max(end for _, end in valid_times) + matching_window_ms
        events = list(
            session.scalars(
                select(VideoEvent)
                .where(
                    VideoEvent.video_id == video.id,
                    VideoEvent.event_type.in_(VISUAL_EVIDENCE_TYPES),
                    VideoEvent.timestamp_ms >= max(0, earliest),
                    VideoEvent.timestamp_ms <= latest,
                )
                .order_by(VideoEvent.timestamp_ms, VideoEvent.id)
            ).all()
        )

    linked = build_trade_evidence_timeline(
        candidates,
        events,
        window_ms=matching_window_ms,
    )
    return {
        "video_id": video.id,
        "analyzer": result.get("analyzer"),
        **linked,
    }
