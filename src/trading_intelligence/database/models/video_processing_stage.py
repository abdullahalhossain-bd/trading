from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin


class VideoProcessingStage(TimestampMixin, Base):
    """Durable checkpoint and verified artifact manifest for one pipeline stage."""

    __tablename__ = "video_processing_stages"
    __table_args__ = (
        UniqueConstraint("job_id", "stage_name", name="uq_video_processing_stage_job_name"),
        Index("ix_video_processing_stages_job_status", "job_id", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(
        ForeignKey("video_processing_jobs.id", ondelete="CASCADE"), nullable=False
    )
    stage_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="pending", nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    input_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    output_artifacts: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    result_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(Text)
