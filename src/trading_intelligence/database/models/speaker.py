from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin, utc_now


class SpeakerProfile(TimestampMixin, Base):
    __tablename__ = "speaker_profiles"
    __table_args__ = (Index("ix_speaker_profiles_status", "identity_status"),)

    speaker_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    identity_status: Mapped[str] = mapped_column(String(24), nullable=False)
    identity_basis: Mapped[str] = mapped_column(String(64), nullable=False)
    cross_video_link_allowed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(256))
    creator_uri: Mapped[str | None] = mapped_column(String(2048))
    languages: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    source_video_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    identity_evidence: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    teaching_observations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    trader_behavior_profile: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    teaching_style: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    profile_version: Mapped[int] = mapped_column(default=1, nullable=False)
    profile_status: Mapped[str] = mapped_column(String(32), default="needs_review", nullable=False)
    safety: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)


class SpeakerTurn(TimestampMixin, Base):
    __tablename__ = "speaker_turns"
    __table_args__ = (
        UniqueConstraint("video_id", "turn_index", name="uq_speaker_turn_video_index"),
        Index("ix_speaker_turns_speaker_time", "speaker_id", "start_ms"),
        Index("ix_speaker_turns_video_time", "video_id", "start_ms"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
    )
    speaker_id: Mapped[str] = mapped_column(
        ForeignKey("speaker_profiles.speaker_id"), nullable=False
    )
    turn_index: Mapped[int] = mapped_column(nullable=False)
    speaker_label: Mapped[str] = mapped_column(String(128), nullable=False)
    start_ms: Mapped[int] = mapped_column(nullable=False)
    end_ms: Mapped[int] = mapped_column(nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str | None] = mapped_column(String(32))
    diarization_confidence: Mapped[float | None]


class SpeakerIdentityEvidence(TimestampMixin, Base):
    __tablename__ = "speaker_identity_evidence"
    __table_args__ = (
        Index("ix_speaker_identity_evidence_speaker", "speaker_id"),
        Index("ix_speaker_identity_evidence_video", "source_video_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    speaker_id: Mapped[str] = mapped_column(
        ForeignKey("speaker_profiles.speaker_id"), nullable=False
    )
    source_video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
    )
    evidence_type: Mapped[str] = mapped_column(String(48), nullable=False)
    value: Mapped[str] = mapped_column(String(512), nullable=False)
    start_ms: Mapped[int | None]
    end_ms: Mapped[int | None]
    quote: Mapped[str] = mapped_column(Text, default="", nullable=False)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False)


class SpeakerProfileVersion(Base):
    __tablename__ = "speaker_profile_versions"
    __table_args__ = (
        UniqueConstraint("speaker_id", "version_number", name="uq_speaker_profile_version"),
        Index("ix_speaker_profile_versions_speaker", "speaker_id", "version_number"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    speaker_id: Mapped[str] = mapped_column(
        ForeignKey("speaker_profiles.speaker_id", ondelete="CASCADE"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(nullable=False)
    profile_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
