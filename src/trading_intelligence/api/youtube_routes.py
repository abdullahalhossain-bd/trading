from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from trading_intelligence.database.models.video import Video, VideoSource
from trading_intelligence.database.session import get_db
from trading_intelligence.governance.audit import append_audit
from trading_intelligence.video.ffmpeg import FFmpegUnavailableError, MediaProcessingError
from trading_intelligence.video.job_queue import enqueue_video_processing
from trading_intelligence.video.media_validation import validate_video_file
from trading_intelligence.video.storage import (
    InsufficientStorageError,
    UnsupportedVideoTypeError,
    VideoStorage,
    VideoStorageError,
    VideoTooLargeError,
)
from trading_intelligence.video.youtube import (
    YouTubeDownloadError,
    YouTubeUnavailableError,
    download_youtube_video,
)

router = APIRouter(prefix="/api/v1/videos", tags=["video-ingestion"])


class YouTubeImportRequest(BaseModel):
    url: str = Field(min_length=12, max_length=2048)


@router.post("/import", status_code=status.HTTP_201_CREATED)
@router.post("/import-youtube", status_code=status.HTTP_201_CREATED)
def import_youtube_video(
    payload: YouTubeImportRequest,
    response: Response,
    session: Session = Depends(get_db),
) -> dict[str, object]:
    """Import one user-provided YouTube video into the same local pipeline as uploads."""
    storage = VideoStorage()
    stored = None
    try:
        storage.root.mkdir(parents=True, exist_ok=True)
        storage.ensure_available_space()
        with TemporaryDirectory(prefix="youtube-import-", dir=storage.root) as temporary:
            metadata, downloaded_path = download_youtube_video(
                payload.url,
                Path(temporary),
                max_size_bytes=storage.max_size_bytes,
            )
            media_probe = validate_video_file(downloaded_path)
            external_id = str(metadata["youtube_id"])
            canonical_url = f"https://www.youtube.com/watch?v={external_id}"

            existing_source = session.scalar(
                select(VideoSource).where(VideoSource.source_uri == canonical_url)
            )
            if existing_source is not None:
                existing_video = session.scalar(
                    select(Video).where(Video.source_id == existing_source.id)
                )
                if existing_video is not None:
                    response.status_code = status.HTTP_200_OK
                    job, created = enqueue_video_processing(
                        session, existing_video.id, retry_failed=True
                    )
                    existing_metadata = dict(existing_video.metadata_json or {})
                    existing_metadata["processing_job_id"] = job.id
                    existing_video.metadata_json = existing_metadata
                    session.commit()
                    return {
                        "video_id": existing_video.id,
                        "job_id": job.id,
                        "job_status": job.status,
                        "job_created": created,
                        "status": "already_imported",
                        "processing_status_url": f"/api/v1/videos/{existing_video.id}/processing",
                        "video": {
                            "id": existing_video.id,
                            "title": existing_video.title,
                            "source_uri": canonical_url,
                            "storage_uri": existing_video.storage_uri,
                            "sha256": existing_video.sha256,
                        },
                    }

            with downloaded_path.open("rb") as stream:
                stored = storage.save_stream(stream, downloaded_path.name)

            source = VideoSource(
                source_type="youtube",
                source_uri=canonical_url,
                title=str(metadata["title"])[:512],
                metadata_json={**metadata, "media_probe": media_probe},
            )
            session.add(source)
            session.flush()

            video = Video(
                source_id=source.id,
                external_id=external_id,
                title=str(metadata["title"])[:512],
                duration_ms=media_probe["duration_ms"],
                status="stored",
                storage_uri=stored.uri,
                sha256=stored.sha256,
                metadata_json={
                    "ingestion": {
                        "status": "stored",
                        "source": "youtube",
                        "size_bytes": stored.size_bytes,
                        "sha256": stored.sha256,
                        "youtube": metadata,
                        "media_validation": "passed",
                    },
                    "media_probe": media_probe,
                },
            )
            session.add(video)
            session.flush()
            job, _ = enqueue_video_processing(session, video.id)
            video_metadata = dict(video.metadata_json or {})
            video_metadata["processing_job_id"] = job.id
            video.metadata_json = video_metadata
            append_audit(
                session,
                actor="local-user",
                action="video.youtube_imported",
                entity_type="video",
                entity_id=video.id,
                details={
                    "youtube_id": external_id,
                    "size_bytes": stored.size_bytes,
                    "sha256": stored.sha256,
                    "processing_job_id": job.id,
                },
            )
            session.commit()
            session.refresh(video)
            return {
                "video_id": video.id,
                "job_id": job.id,
                "job_status": job.status,
                "status": "stored_processing_queued",
                "video": {
                    "id": video.id,
                    "title": video.title,
                    "duration_ms": video.duration_ms,
                    "source_uri": canonical_url,
                    "storage_uri": video.storage_uri,
                    "sha256": video.sha256,
                    "status": video.status,
                },
                "processing_status_url": f"/api/v1/videos/{video.id}/processing",
            }
    except UnsupportedVideoTypeError as exc:
        session.rollback()
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except VideoTooLargeError as exc:
        session.rollback()
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InsufficientStorageError as exc:
        session.rollback()
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    except VideoStorageError as exc:
        session.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FFmpegUnavailableError as exc:
        session.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except MediaProcessingError as exc:
        session.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        session.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except YouTubeUnavailableError as exc:
        session.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except YouTubeDownloadError as exc:
        session.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IntegrityError as exc:
        session.rollback()
        if stored is not None:
            stored.path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=409, detail="This YouTube video is already registered."
        ) from exc
    except Exception:
        session.rollback()
        if stored is not None:
            stored.path.unlink(missing_ok=True)
        raise
