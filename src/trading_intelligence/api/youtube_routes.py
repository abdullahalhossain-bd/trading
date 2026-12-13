from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.models.video_processing_job import VideoProcessingJob
from trading_intelligence.database.models.youtube_download_job import YouTubeDownloadJob
from trading_intelligence.database.session import get_db
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.youtube import canonicalize_youtube_url
from trading_intelligence.video.youtube_download_queue import enqueue_youtube_download

router = APIRouter(prefix="/api/v1/videos", tags=["video-ingestion"])


class YouTubeImportRequest(BaseModel):
    url: str = Field(min_length=12, max_length=2048)


def _download_job_payload(job: YouTubeDownloadJob) -> dict[str, object]:
    return {
        "download_job_id": job.id,
        "source_url": job.source_url,
        "status": job.status,
        "attempts": job.attempts,
        "max_attempts": job.max_attempts,
        "available_at": job.available_at.isoformat(),
        "last_error": job.last_error,
        "video_id": job.video_id,
        "result": job.result_json or {},
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


@router.post("/import", status_code=status.HTTP_202_ACCEPTED)
@router.post("/import-youtube", status_code=status.HTTP_202_ACCEPTED)
@router.post("/from-url", status_code=status.HTTP_202_ACCEPTED)
def import_youtube_video(
    payload: YouTubeImportRequest,
    response: Response,
    session: Session = Depends(get_db),
) -> dict[str, object]:
    """Queue a YouTube source download and return without downloading in the API process."""
    try:
        canonical_url = canonicalize_youtube_url(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    existing_source = session.scalar(
        select(VideoSource).where(VideoSource.source_uri == canonical_url)
    )
    if existing_source is not None:
        existing_video = session.scalar(
            select(Video).where(Video.source_id == existing_source.id)
        )
        if existing_video is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "This YouTube source is registered but has no stored video; "
                    "manual recovery is required."
                ),
            )
        processing_job, created = enqueue_video_processing(
            session, existing_video.id, retry_failed=True
        )
        metadata = dict(existing_video.metadata_json or {})
        metadata["processing_job_id"] = processing_job.id
        existing_video.metadata_json = metadata
        session.commit()
        response.status_code = status.HTTP_200_OK
        return {
            "status": "already_imported",
            "video_id": existing_video.id,
            "processing_job_id": processing_job.id,
            "processing_job_created": created,
            "processing_status_url": f"/api/v1/videos/{existing_video.id}/processing",
            "video": {
                "id": existing_video.id,
                "title": existing_video.title,
                "source_uri": canonical_url,
                "storage_uri": existing_video.storage_uri,
                "sha256": existing_video.sha256,
            },
        }

    job, queued = enqueue_youtube_download(session, canonical_url, retry_failed=True)
    session.commit()
    session.refresh(job)
    return {
        "status": job.status,
        "queued": queued,
        **_download_job_payload(job),
        "status_url": f"/api/v1/videos/youtube-imports/{job.id}",
    }


@router.get("/youtube-imports/{job_id}")
def get_youtube_import_status(
    job_id: int,
    session: Session = Depends(get_db),
) -> dict[str, object]:
    job = session.get(YouTubeDownloadJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="YouTube download job not found.")
    payload = _download_job_payload(job)
    if job.video_id is not None:
        processing_job = session.scalar(
            select(VideoProcessingJob)
            .where(VideoProcessingJob.video_id == job.video_id)
            .order_by(VideoProcessingJob.id.desc())
        )
        payload["processing_job"] = (
            {
                "job_id": processing_job.id,
                "status": processing_job.status,
                "last_error": processing_job.last_error,
            }
            if processing_job is not None
            else None
        )
        payload["processing_status_url"] = f"/api/v1/videos/{job.video_id}/processing"
    return payload
