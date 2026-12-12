from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from trading_intelligence.api.routes import require_zone_reviewer
from trading_intelligence.database.models.video import Video, VideoEvent
from trading_intelligence.database.session import get_db
from trading_intelligence.video.market_clock_calibration import (
    MarketClockCalibrationError,
    calibrate_video_market_clock,
    map_video_timestamp_to_market_utc,
)

router = APIRouter(prefix="/api/v1", tags=["video-market-clock"])
_EVENT_TYPE = "market_clock_anchor_verified"
_REVOKED_EVENT_TYPE = "market_clock_anchor_revoked"


class MarketClockAnchorInput(BaseModel):
    video_timestamp_ms: int = Field(ge=0)
    market_time_utc: str = Field(min_length=20, max_length=64)
    source_id: str = Field(min_length=1, max_length=200)


class MarketClockAnchorBatch(BaseModel):
    anchors: list[MarketClockAnchorInput] = Field(min_length=3, max_length=50)
    max_drift_ppm: float = Field(default=2_000, ge=0, le=100_000)
    max_residual_ms: float = Field(default=1_500, gt=0, le=60_000)


class MarketClockAnchorRevocation(BaseModel):
    reason: str = Field(min_length=8, max_length=1000)


@router.post(
    "/videos/{video_id}/market-clock-anchors",
    status_code=status.HTTP_201_CREATED,
)
def add_market_clock_anchors(
    video_id: int,
    payload: MarketClockAnchorBatch,
    session: Session = Depends(get_db),
    reviewer_token: str | None = Header(default=None, alias="X-Reviewer-Token"),
) -> dict:
    """Append reviewer-verified anchors; clients cannot self-assert reviewer identity."""
    reviewer = require_zone_reviewer(reviewer_token)
    if session.get(Video, video_id) is None:
        raise HTTPException(status_code=404, detail="Video not found.")

    video_times = [item.video_timestamp_ms for item in payload.anchors]
    source_ids = [item.source_id for item in payload.anchors]
    if len(set(video_times)) != len(video_times) or len(set(source_ids)) != len(source_ids):
        raise HTTPException(
            status_code=422,
            detail="Anchor timestamps and source IDs must be unique.",
        )

    existing = list(
        session.scalars(
            select(VideoEvent).where(
                VideoEvent.video_id == video_id,
                VideoEvent.event_type == _EVENT_TYPE,
            )
        ).all()
    )
    existing_ids = {
        str((item.payload or {}).get("source_id")) for item in existing
    }
    existing_times = {item.timestamp_ms for item in existing}
    if existing_ids.intersection(source_ids) or existing_times.intersection(video_times):
        raise HTTPException(
            status_code=409,
            detail="A clock anchor source or timestamp already exists.",
        )

    try:
        for item in payload.anchors:
            session.add(
                VideoEvent(
                    video_id=video_id,
                    event_type=_EVENT_TYPE,
                    timestamp_ms=item.video_timestamp_ms,
                    description="Reviewer-verified chart clock anchor",
                    payload={
                        "source_id": item.source_id,
                        "market_time_utc": item.market_time_utc,
                        "verified": True,
                        "reviewer": reviewer,
                    },
                    idempotency_key=(
                        f"video:{video_id}:market_clock_anchor:{item.source_id}"
                    ),
                )
            )
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=409,
            detail="Clock anchor conflicts with existing evidence.",
        ) from exc
    return get_market_clock_calibration(
        video_id,
        session,
        max_drift_ppm=payload.max_drift_ppm,
        max_residual_ms=payload.max_residual_ms,
    )


@router.post("/videos/{video_id}/market-clock-anchors/{source_id}/revoke")
def revoke_market_clock_anchor(
    video_id: int,
    source_id: str,
    payload: MarketClockAnchorRevocation,
    session: Session = Depends(get_db),
    reviewer_token: str | None = Header(default=None, alias="X-Reviewer-Token"),
) -> dict:
    """Append a reviewer-attributed revocation; never delete original evidence."""
    reviewer = require_zone_reviewer(reviewer_token)
    if session.get(Video, video_id) is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    events = list(
        session.scalars(
            select(VideoEvent).where(
                VideoEvent.video_id == video_id,
                VideoEvent.event_type.in_([_EVENT_TYPE, _REVOKED_EVENT_TYPE]),
            )
        ).all()
    )
    anchor = next(
        (
            item for item in events
            if item.event_type == _EVENT_TYPE
            and (item.payload or {}).get("source_id") == source_id
        ),
        None,
    )
    if anchor is None:
        raise HTTPException(status_code=404, detail="Clock anchor not found.")
    if any(
        item.event_type == _REVOKED_EVENT_TYPE
        and (item.payload or {}).get("source_id") == source_id
        for item in events
    ):
        raise HTTPException(status_code=409, detail="Clock anchor is already revoked.")
    try:
        session.add(
            VideoEvent(
                video_id=video_id,
                event_type=_REVOKED_EVENT_TYPE,
                timestamp_ms=anchor.timestamp_ms,
                description="Reviewer-revoked chart clock anchor",
                payload={
                    "source_id": source_id,
                    "reason": payload.reason,
                    "reviewer": reviewer,
                },
                idempotency_key=(
                    f"video:{video_id}:market_clock_anchor_revoked:{source_id}"
                ),
            )
        )
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=409,
            detail="Clock anchor revocation conflicts with existing evidence.",
        ) from exc
    return get_market_clock_calibration(video_id, session)


@router.get("/videos/{video_id}/market-clock-calibration")
def get_market_clock_calibration(
    video_id: int,
    session: Session = Depends(get_db),
    max_drift_ppm: float = 2_000,
    max_residual_ms: float = 1_500,
    video_timestamp_ms: int | None = None,
) -> dict:
    """Return a reproducible calibration and optionally map one frame timestamp."""
    if session.get(Video, video_id) is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    events = list(
        session.scalars(
            select(VideoEvent)
            .where(
                VideoEvent.video_id == video_id,
                VideoEvent.event_type.in_([_EVENT_TYPE, _REVOKED_EVENT_TYPE]),
            )
            .order_by(VideoEvent.timestamp_ms, VideoEvent.id)
        ).all()
    )
    revoked_ids = {
        str((item.payload or {}).get("source_id"))
        for item in events
        if item.event_type == _REVOKED_EVENT_TYPE
    }
    anchors = [
        {
            "video_timestamp_ms": item.timestamp_ms,
            "market_time_utc": (item.payload or {}).get("market_time_utc"),
            "source_id": (item.payload or {}).get("source_id"),
            "verified": (item.payload or {}).get("verified") is True,
            "reviewer": (item.payload or {}).get("reviewer"),
        }
        for item in events
        if item.event_type == _EVENT_TYPE
        and str((item.payload or {}).get("source_id")) not in revoked_ids
    ]
    revocations = [
        {
            "source_id": (item.payload or {}).get("source_id"),
            "reason": (item.payload or {}).get("reason"),
            "reviewer": (item.payload or {}).get("reviewer"),
        }
        for item in events
        if item.event_type == _REVOKED_EVENT_TYPE
    ]
    try:
        calibration = calibrate_video_market_clock(
            anchors,
            max_drift_ppm=max_drift_ppm,
            max_residual_ms=max_residual_ms,
        )
    except MarketClockCalibrationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    frame_mapping = (
        map_video_timestamp_to_market_utc(video_timestamp_ms, calibration)
        if video_timestamp_ms is not None
        else None
    )
    return {
        "video_id": video_id,
        "anchor_count": len(anchors),
        "anchors": anchors,
        "revocations": revocations,
        "calibration": calibration,
        "frame_mapping": frame_mapping,
        "status": calibration["status"],
    }
