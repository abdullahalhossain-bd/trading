from typing import TYPE_CHECKING

from sqlalchemy import JSON, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin

if TYPE_CHECKING:
    from trading_intelligence.database.models.trade import Trade
    from trading_intelligence.database.models.video import Video


class Evidence(TimestampMixin, Base):
    __tablename__ = "evidence"
    __table_args__ = (Index("ix_evidence_video_type", "video_id", "evidence_type"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False)
    video_event_id: Mapped[int | None] = mapped_column(ForeignKey("video_events.id"))
    evidence_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_timestamp_ms: Mapped[int | None]
    content_text: Mapped[str | None] = mapped_column(Text)
    artifact_uri: Mapped[str | None] = mapped_column(String(2048))
    sha256: Mapped[str | None] = mapped_column(String(64))
    confidence: Mapped[float | None]
    verification_status: Mapped[str] = mapped_column(
        String(32), default="unverified", nullable=False
    )
    provenance: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    video: Mapped["Video"] = relationship(back_populates="evidence")
    trade_evidence: Mapped[list["TradeEvidence"]] = relationship(back_populates="evidence")


class TradeEvidence(TimestampMixin, Base):
    __tablename__ = "trade_evidence"
    __table_args__ = (Index("ix_trade_evidence_trade", "trade_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    trade_id: Mapped[int] = mapped_column(ForeignKey("trades.id"), nullable=False)
    evidence_id: Mapped[int] = mapped_column(ForeignKey("evidence.id"), nullable=False)
    relevance: Mapped[str | None] = mapped_column(String(64))
    notes: Mapped[str | None] = mapped_column(Text)

    evidence: Mapped["Evidence"] = relationship(back_populates="trade_evidence")
    trade: Mapped["Trade"] = relationship(back_populates="evidence_links")
