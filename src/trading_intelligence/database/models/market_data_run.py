from datetime import datetime

from sqlalchemy import JSON, DateTime, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin


class MarketDataRun(TimestampMixin, Base):
    """Audit record for each explicitly started market-data collection cycle."""

    __tablename__ = "market_data_runs"
    __table_args__ = (Index("ix_market_data_runs_broker_started", "broker", "started_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    broker: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    candles_received: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    candles_upserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ticks_received: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ticks_upserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gaps_detected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    details: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
