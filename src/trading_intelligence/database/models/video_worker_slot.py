from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from trading_intelligence.database.base import Base


class VideoWorkerSlot(Base):
    """A global lease slot limiting simultaneous video jobs across worker processes."""

    __tablename__ = "video_worker_slots"

    slot_number: Mapped[int] = mapped_column(primary_key=True)
    lease_owner: Mapped[str | None] = mapped_column(String(128))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
