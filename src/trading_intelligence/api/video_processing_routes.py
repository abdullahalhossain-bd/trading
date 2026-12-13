"""Durable video-processing enqueue and status endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.video import Video
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.session import get_db
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.stage_checkpoints import get_stage_snapshot

router = APIRouter(prefix="/api/v1/videos", tags=["video-processing"])


def _job_payload(job: VideoProcessingJob | None, session: Session | None = None) -> dict | None:
    if job is None:
        return None
    return {
        "job_id": job.id,
        "video_id": job.video_id,
        "pipeline_version": job.pipeline_version,
        "status": job.status,
        "attempts": job.attempts,
        "max_attempts": job.max_attempts,
        "available_at": job.available_at.isoformat(),
        "lease_expires_at": (job.lease_expires_at.isoformat() if job.lease_expires_at else None),
        "last_error": job.last_error,
        "result": job.result_json or {},
        "stages": get_stage_snapshot(session, job.id) if session is not None else [],
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


@router.post("/{video_id}/process", status_code=202)
def start_video_processing(video_id: int, session: Session = Depends(get_db)) -> dict:
    """Persist a processing job; a separate worker process executes it."""
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    if not video.storage_uri:
        raise HTTPException(status_code=409, detail="Video has no local storage file.")

    job, created = enqueue_video_processing(session, video_id, retry_failed=True)
    metadata = dict(video.metadata_json or {})
    metadata["processing_job_id"] = job.id
    video.metadata_json = metadata
    session.commit()
    return {
        "video_id": video_id,
        "job_id": job.id,
        "status": job.status,
        "created": created,
        "already_active": not created and job.status in {"queued", "running", "retrying"},
    }


@router.get("/{video_id}/processing")
def get_video_processing_status(video_id: int, session: Session = Depends(get_db)) -> dict:
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    metadata = video.metadata_json or {}
    state = metadata.get("automatic_processing") or {
        "status": "not_started",
        "progress_percent": 0,
        "completed_stages": [],
    }
    job = session.scalar(
        select(VideoProcessingJob)
        .where(VideoProcessingJob.video_id == video_id)
        .order_by(VideoProcessingJob.id.desc())
    )
    return {
        "video_id": video_id,
        "video_status": video.status,
        "processing": state,
        "job": _job_payload(job, session),
        "observation_ledger": metadata.get("observation_ledger"),
        "zone_evidence": metadata.get("zone_evidence"),
        "qwen_transcript_intelligence": metadata.get("qwen_transcript_intelligence"),
        "strategy_research": metadata.get("strategy_research"),
        "learning_orchestration": metadata.get("learning_orchestration"),
        "backtest_validation": metadata.get("backtest_validation"),
        "auto_self_learning": metadata.get("auto_self_learning"),
        "trader_thinking": metadata.get("trader_thinking"),
        "safety": {
            "live_execution_enabled": False,
            "paper_trading_enabled": False,
        },
    }


@router.get("/jobs/{job_id}")
def get_video_job_status(job_id: int, session: Session = Depends(get_db)) -> dict:
    job = session.get(VideoProcessingJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video processing job not found.")
    return _job_payload(job, session) or {}
