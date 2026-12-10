from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin

if TYPE_CHECKING:
    from trading_intelligence.database.models.evidence import Evidence
    from trading_intelligence.database.models.trader import Trader


class VideoSource(TimestampMixin, Base):
    __tablename__ = "video_sources"

    id: Mapped[int] = mapped_column(primary_key=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_uri: Mapped[str] = mapped_column(String(2048), nullable=False, unique=True)
    title: Mapped[str | None] = mapped_column(String(512))
    status: Mapped[str] = mapped_column(String(32), default="registered", nullable=False)
    metadata_json: Mapped[dict] = mapped_column("metadata", JSON, default=dict, nullable=False)

    videos: Mapped[list["Video"]] = relationship(back_populates="source")


class Video(TimestampMixin, Base):
    __tablename__ = "videos"
    __table_args__ = (
        Index("ix_videos_trader_status", "trader_id", "status"),
        Index("ix_videos_sha256", "sha256"),
        UniqueConstraint("source_id", "external_id", name="uq_videos_source_external"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("video_sources.id"), nullable=False)
    trader_id: Mapped[int | None] = mapped_column(ForeignKey("traders.id"))
    external_id: Mapped[str | None] = mapped_column(String(512))
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    recorded_at: Mapped[datetime | None]
    status: Mapped[str] = mapped_column(String(32), default="registered", nullable=False)
    storage_uri: Mapped[str | None] = mapped_column(String(2048))
    sha256: Mapped[str | None] = mapped_column(String(64))
    language: Mapped[str | None] = mapped_column(String(16))
    metadata_json: Mapped[dict] = mapped_column("metadata", JSON, default=dict, nullable=False)

    source: Mapped["VideoSource"] = relationship(back_populates="videos")
    trader: Mapped["Trader | None"] = relationship(back_populates="videos")
    events: Mapped[list["VideoEvent"]] = relationship(back_populates="video")
    evidence: Mapped[list["Evidence"]] = relationship(back_populates="video")


class VideoEvent(TimestampMixin, Base):
    __tablename__ = "video_events"
    __table_args__ = (
        Index("ix_video_events_video_time", "video_id", "timestamp_ms"),
        Index("uq_video_events_idempotency_key", "idempotency_key", unique=True),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_timestamp_ms: Mapped[int | None] = mapped_column(Integer)
    description: Mapped[str | None] = mapped_column(Text)
    payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(255))
    confidence: Mapped[float | None]

    video: Mapped["Video"] = relationship(back_populates="events")
