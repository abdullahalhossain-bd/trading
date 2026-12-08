from typing import TYPE_CHECKING

from sqlalchemy import Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin

if TYPE_CHECKING:
    from trading_intelligence.database.models.strategy import Strategy
    from trading_intelligence.database.models.trade import Trade
    from trading_intelligence.database.models.video import Video


class Trader(TimestampMixin, Base):
    __tablename__ = "traders"
    __table_args__ = (Index("ix_traders_status", "status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    channel_url: Mapped[str | None] = mapped_column(String(2048))
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="candidate", nullable=False)
    is_primary: Mapped[bool] = mapped_column(default=False, nullable=False)

    videos: Mapped[list["Video"]] = relationship(back_populates="trader")
    strategies: Mapped[list["Strategy"]] = relationship(back_populates="trader")
    trades: Mapped[list["Trade"]] = relationship(back_populates="trader")
