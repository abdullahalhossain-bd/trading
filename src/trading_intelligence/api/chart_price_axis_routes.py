from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import delete
from sqlalchemy.orm import Session

from trading_intelligence.database.models.video import Video, VideoEvent
from trading_intelligence.database.session import get_db
from trading_intelligence.governance.audit import append_audit
from trading_intelligence.video.chart_price_axis import (
    DETECTOR_VERSION,
    calibrate_chart_price_axis,
)
from trading_intelligence.video.chart_structure import (
    ChartStructureFrameError,
    ChartStructureUnavailableError,
    analyze_chart_structure,
)
from trading_intelligence.video.chart_vision import (
    ChartFrameReadError,
    ChartOCRUnavailableError,
    analyze_chart_frame,
)
from trading_intelligence.video.storage import VideoStorage

router = APIRouter(prefix="/api/v1", tags=["chart-vision"])


@router.post("/videos/{video_id}/calibrate-chart-price-axis/{frame_index}")
def calibrate_video_chart_price_axis(
    video_id: int, frame_index: int, session: Session = Depends(get_db)
) -> dict:
    """Calibrate chart pixel y coordinates using OCR price-axis tick candidates."""
    if frame_index < 1:
        raise HTTPException(status_code=422, detail="frame_index must be at least 1.")
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    extraction = (video.metadata_json or {}).get("frame_extraction")
    if not extraction or not extraction.get("output_dir"):
        raise HTTPException(
            status_code=409, detail="Extract video frames before chart calibration."
        )
    fps = extraction.get("fps")
    if not isinstance(fps, (int, float)) or fps <= 0:
        raise HTTPException(status_code=409, detail="Frame extraction metadata has no valid FPS.")

    storage = VideoStorage()
    frame_dir = (storage.root / extraction["output_dir"]).resolve()
    if frame_dir == storage.root or storage.root not in frame_dir.parents:
        raise HTTPException(status_code=422, detail="Invalid frame directory metadata.")
    frame_path = (frame_dir / f"frame_{frame_index:06d}.jpg").resolve()
    if frame_path.parent != frame_dir:
        raise HTTPException(status_code=422, detail="Invalid frame path.")
    if not frame_path.is_file():
        raise HTTPException(status_code=404, detail="Extracted frame was not found.")

    try:
        ocr = analyze_chart_frame(frame_path)
        structure = analyze_chart_structure(frame_path)
    except (ChartOCRUnavailableError, ChartStructureUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ChartFrameReadError, ChartStructureFrameError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    result = calibrate_chart_price_axis(ocr, structure)
    timestamp_ms = round((frame_index - 1) * 1000 / float(fps))
    session.execute(
        delete(VideoEvent).where(
            VideoEvent.video_id == video.id,
            VideoEvent.event_type == "chart_price_axis_calibration",
            VideoEvent.payload["detector"].as_string() == DETECTOR_VERSION,
            VideoEvent.payload["frame_index"].as_integer() == frame_index,
        )
    )
    event = VideoEvent(
        video_id=video.id,
        event_type="chart_price_axis_calibration",
        timestamp_ms=timestamp_ms,
        description=(
            f"Axis calibration {result['status']}: "
            f"{result.get('inlier_count', 0)} inlier ticks."
        ),
        payload={
            "detector": DETECTOR_VERSION,
            "frame_index": frame_index,
            "ocr_engine": ocr.get("engine"),
            "chart_structure_detector": structure.get("detector"),
            **result,
        },
        confidence=None,
    )
    session.add(event)
    metadata = dict(video.metadata_json or {})
    metadata["chart_price_axis"] = {
        "status": result["status"],
        "detector": DETECTOR_VERSION,
        "last_frame_index": frame_index,
        "last_analyzed_at_ms": timestamp_ms,
    }
    video.metadata_json = metadata
    append_audit(
        session,
        actor="local-user",
        action="video.chart_price_axis_calibrated",
        entity_type="video",
        entity_id=video.id,
        details={
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "status": result["status"],
            "tick_count": result.get("tick_count", 0),
            "inlier_count": result.get("inlier_count", 0),
            "price_candidate_count": len(result.get("price_candidates", [])),
        },
    )
    session.commit()
    session.refresh(event)
    return {
        "video_id": video.id,
        "event_id": event.id,
        "timestamp_ms": timestamp_ms,
        "evidence_status": "unverified",
        "ocr": {
            "word_count": ocr.get("word_count", 0),
            "mean_word_confidence": ocr.get("mean_word_confidence"),
            "fields": ocr.get("fields", {}),
        },
        **result,
    }
