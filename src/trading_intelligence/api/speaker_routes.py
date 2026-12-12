from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from trading_intelligence.api.routes import require_zone_reviewer
from trading_intelligence.database.models import Video
from trading_intelligence.database.models.speaker import (
    SpeakerProfile,
    SpeakerProfileVersion,
    SpeakerTurn,
)
from trading_intelligence.database.session import get_db
from trading_intelligence.learning.speaker_identity import SpeakerIdentityError
from trading_intelligence.learning.speaker_persistence import persist_video_speakers

router = APIRouter(prefix="/api/v1", tags=["speaker-learning"])


class SpeakerTurnInput(BaseModel):
    speaker_label: str = Field(min_length=1, max_length=128)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=4000)
    language: str | None = Field(default=None, max_length=32)
    confidence: float | None = Field(default=None, ge=0, le=1)


class SpeakerEvidenceInput(BaseModel):
    evidence_type: str = Field(min_length=1, max_length=48)
    value: str = Field(min_length=1, max_length=512)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, gt=0)
    quote: str = Field(default="", max_length=1000)


class VideoSpeakerIngest(BaseModel):
    turns: list[SpeakerTurnInput] = Field(default_factory=list, max_length=10000)
    creator_uri: str | None = Field(default=None, max_length=2048)
    human_confirmed_speaker_id: str | None = Field(default=None, max_length=256)
    display_name: str | None = Field(default=None, max_length=256)
    languages: list[str] = Field(default_factory=list, max_length=20)
    identity_evidence: list[SpeakerEvidenceInput] = Field(default_factory=list, max_length=100)
    teaching_observations: list[dict] = Field(default_factory=list, max_length=1000)


@router.post("/videos/{video_id}/speakers", status_code=status.HTTP_201_CREATED)
def ingest_video_speakers(
    video_id: int,
    payload: VideoSpeakerIngest,
    session: Session = Depends(get_db),
    reviewer_token: str | None = Header(default=None, alias="X-Reviewer-Token"),
) -> dict:
    """Persist supplied diarization output; this endpoint does not run a diarization model."""
    video = session.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    try:
        if payload.human_confirmed_speaker_id is not None:
            require_zone_reviewer(reviewer_token)
        result = persist_video_speakers(
            session,
            video_id=video_id,
            diarization_turns=[item.model_dump() for item in payload.turns],
            creator_uri=payload.creator_uri,
            human_confirmed_speaker_id=payload.human_confirmed_speaker_id,
            identity_evidence=[item.model_dump() for item in payload.identity_evidence],
            teaching_observations=payload.teaching_observations,
            languages=payload.languages,
            display_name=payload.display_name,
        )
        session.commit()
    except SpeakerIdentityError as exc:
        session.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=409, detail="Speaker evidence conflicts with persisted data."
        ) from exc
    return result


@router.get("/speakers")
def list_speaker_profiles(session: Session = Depends(get_db)) -> list[dict]:
    profiles = session.scalars(
        select(SpeakerProfile).order_by(SpeakerProfile.updated_at.desc())
    ).all()
    return [_profile_dict(item) for item in profiles]


@router.get("/speakers/{speaker_id}")
def get_speaker_profile(speaker_id: str, session: Session = Depends(get_db)) -> dict:
    profile = session.get(SpeakerProfile, speaker_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Speaker profile not found.")
    return _profile_dict(profile)


@router.get("/speakers/{speaker_id}/versions")
def list_speaker_profile_versions(
    speaker_id: str, session: Session = Depends(get_db)
) -> list[dict]:
    if session.get(SpeakerProfile, speaker_id) is None:
        raise HTTPException(status_code=404, detail="Speaker profile not found.")
    versions = session.scalars(
        select(SpeakerProfileVersion)
        .where(SpeakerProfileVersion.speaker_id == speaker_id)
        .order_by(SpeakerProfileVersion.version_number)
    ).all()
    return [
        {
            "version_number": item.version_number,
            "profile": item.profile_json,
            "created_at": item.created_at.isoformat(),
        }
        for item in versions
    ]


@router.get("/videos/{video_id}/speakers")
def list_video_speakers(video_id: int, session: Session = Depends(get_db)) -> dict:
    if session.get(Video, video_id) is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    turns = session.scalars(
        select(SpeakerTurn).where(SpeakerTurn.video_id == video_id).order_by(SpeakerTurn.start_ms)
    ).all()
    speaker_ids = {item.speaker_id for item in turns}
    speaker_ids.update(
        profile.speaker_id
        for profile in session.scalars(select(SpeakerProfile)).all()
        if str(video_id) in (profile.source_video_ids or [])
    )
    profiles = [session.get(SpeakerProfile, speaker_id) for speaker_id in sorted(speaker_ids)]
    return {
        "video_id": video_id,
        "profiles": [_profile_dict(item) for item in profiles if item is not None],
        "turns": [
            {
                "id": item.id,
                "speaker_id": item.speaker_id,
                "speaker_label": item.speaker_label,
                "turn_index": item.turn_index,
                "start_ms": item.start_ms,
                "end_ms": item.end_ms,
                "text": item.text,
                "language": item.language,
                "confidence": item.diarization_confidence,
            }
            for item in turns
        ],
        "status": "diarization_persisted" if turns else "awaiting_diarization",
    }


def _profile_dict(item: SpeakerProfile) -> dict:
    return {
        "speaker_id": item.speaker_id,
        "identity_status": item.identity_status,
        "identity_basis": item.identity_basis,
        "cross_video_link_allowed": item.cross_video_link_allowed,
        "display_name": item.display_name,
        "creator_uri": item.creator_uri,
        "languages": item.languages,
        "source_video_ids": item.source_video_ids,
        "identity_evidence": item.identity_evidence,
        "teaching_observations": item.teaching_observations,
        "teaching_style": item.teaching_style,
        "profile_version": item.profile_version,
        "profile_status": item.profile_status,
        "safety": item.safety,
    }
