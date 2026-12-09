"""Automatic video-processing status and retry endpoints."""
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session

from trading_intelligence.database.models.video import Video
from trading_intelligence.database.session import get_db
from trading_intelligence.video.pipeline import process_video_pipeline

router = APIRouter(prefix="/api/v1/videos", tags=["video-processing"])


@router.post("/{video_id}/process", status_code=202)
def start_video_processing(video_id: int, background_tasks: BackgroundTasks,
                           session: Session = Depends(get_db)) -> dict:
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    if not video.storage_uri:
        raise HTTPException(status_code=409, detail="Video has no local storage file.")
    state = (video.metadata_json or {}).get("automatic_processing") or {}
    if state.get("status") == "processing":
        return {"video_id": video_id, "status": "processing", "already_running": True}
    background_tasks.add_task(process_video_pipeline, video_id)
    return {"video_id": video_id, "status": "queued"}


@router.get("/{video_id}/processing")
def get_video_processing_status(video_id: int,
                                session: Session = Depends(get_db)) -> dict:
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    metadata = video.metadata_json or {}
    state = metadata.get("automatic_processing") or {
        "status": "not_started", "progress_percent": 0, "completed_stages": []}
    return {"video_id": video_id, "video_status": video.status,
            "processing": state, "observation_ledger": metadata.get("observation_ledger")}
