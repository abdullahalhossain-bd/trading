from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Float, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin


class MarketTick(TimestampMixin, Base):
    """Raw sampled MT5 quote tick, deduplicated by broker symbol and millisecond."""

    __tablename__ = "market_ticks"
    __table_args__ = (
        UniqueConstraint(
            "broker",
            "symbol",
            "timestamp_msc",
            name="uq_market_tick_identity",
        ),
        Index("ix_market_ticks_symbol_time", "symbol", "timestamp_msc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    broker: Mapped[str] = mapped_column(String(64), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    timestamp_msc: Mapped[int] = mapped_column(BigInteger, nullable=False)
    bid: Mapped[float] = mapped_column(Float, nullable=False)
    ask: Mapped[float] = mapped_column(Float, nullable=False)
    last: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
