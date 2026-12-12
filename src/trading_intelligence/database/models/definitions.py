from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin, utc_now


class DefinitionCandidate(TimestampMixin, Base):
    """Immutable, evidence-backed candidate version for one trading concept."""

    __tablename__ = "definition_candidates"
    __table_args__ = (
        UniqueConstraint(
            "concept_key",
            "source_video_id",
            "version_number",
            name="uq_definition_candidate_video_version",
        ),
        Index("ix_definition_candidates_concept_status", "concept_key", "status"),
        Index("ix_definition_candidates_video", "source_video_id"),
        {"extend_existing": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    concept_key: Mapped[str] = mapped_column(String(48), nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
    )
    source_speaker_id: Mapped[str | None] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(32), default="research_candidate", nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    conditions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    exceptions: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    dimensions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    evidence_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    definition_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class DefinitionEvidence(Base):
    """Verbatim source evidence; transcript text is never rewritten."""

    __tablename__ = "definition_evidence"
    __table_args__ = (
        UniqueConstraint(
            "definition_id",
            "source_video_id",
            "segment_index",
            "evidence_kind",
            name="uq_definition_evidence_segment_kind",
        ),
        Index("ix_definition_evidence_video_time", "source_video_id", "start_ms"),
        {"extend_existing": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    definition_id: Mapped[int] = mapped_column(
        ForeignKey("definition_candidates.id", ondelete="CASCADE"), nullable=False
    )
    source_video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
    )
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_ms: Mapped[int | None] = mapped_column(Integer)
    end_ms: Mapped[int | None] = mapped_column(Integer)
    speaker_id: Mapped[str | None] = mapped_column(String(256))
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    dimensions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    chart_event_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class DefinitionExample(Base):
    """Positive, negative, ambiguous, and explanation-only teaching examples."""

    __tablename__ = "definition_examples"
    __table_args__ = (
        Index("ix_definition_examples_definition_label", "definition_id", "label"),
        Index("ix_definition_examples_video_time", "source_video_id", "start_ms"),
        {"extend_existing": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    definition_id: Mapped[int] = mapped_column(
        ForeignKey("definition_candidates.id", ondelete="CASCADE"), nullable=False
    )
    source_video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
    )
    start_ms: Mapped[int | None] = mapped_column(Integer)
    end_ms: Mapped[int | None] = mapped_column(Integer)
    label: Mapped[str] = mapped_column(String(24), nullable=False)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    observed_conditions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    review_status: Mapped[str] = mapped_column(String(24), default="needs_review", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class DefinitionValidationRun(Base):
    """Immutable metrics from a labelled, reproducible chart validation dataset."""

    __tablename__ = "definition_validation_runs"
    __table_args__ = (
        Index("ix_definition_validation_definition_created", "definition_id", "created_at"),
        {"extend_existing": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    definition_id: Mapped[int] = mapped_column(
        ForeignKey("definition_candidates.id", ondelete="CASCADE"), nullable=False
    )
    dataset_id: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    timeframe: Mapped[str | None] = mapped_column(String(16))
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    positive_count: Mapped[int] = mapped_column(Integer, nullable=False)
    negative_count: Mapped[int] = mapped_column(Integer, nullable=False)
    metrics: Mapped[dict] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class DefinitionApproval(Base):
    """Human review decision; approval is separate from model confidence."""

    __tablename__ = "definition_approvals"
    __table_args__ = {"extend_existing": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    definition_id: Mapped[int] = mapped_column(
        ForeignKey("definition_candidates.id", ondelete="CASCADE"), nullable=False
    )
    reviewer: Mapped[str] = mapped_column(String(128), nullable=False)
    decision: Mapped[str] = mapped_column(String(24), nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
