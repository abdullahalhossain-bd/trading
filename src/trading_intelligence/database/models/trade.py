from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import JSON, ForeignKey, Index, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin

if TYPE_CHECKING:
    from trading_intelligence.database.models.evidence import TradeEvidence
    from trading_intelligence.database.models.strategy import Strategy, StrategyVersion
    from trading_intelligence.database.models.trader import Trader


class Trade(TimestampMixin, Base):
    __tablename__ = "trades"
    __table_args__ = (
        Index("ix_trades_market_status", "market", "status"),
        Index("ix_trades_opened_at", "opened_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    trader_id: Mapped[int | None] = mapped_column(ForeignKey("traders.id"))
    strategy_id: Mapped[int | None] = mapped_column(ForeignKey("strategies.id"))
    strategy_version_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_versions.id"))
    video_id: Mapped[int | None] = mapped_column(ForeignKey("videos.id"))
    market: Mapped[str] = mapped_column(String(32), nullable=False)
    timeframe: Mapped[str | None] = mapped_column(String(16))
    direction: Mapped[str | None] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(32), default="reconstructed", nullable=False)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="unverified", nullable=False
    )
    opened_at: Mapped[datetime | None]
    closed_at: Mapped[datetime | None]
    entry_price: Mapped[float | None] = mapped_column(Numeric(20, 8))
    stop_loss: Mapped[float | None] = mapped_column(Numeric(20, 8))
    take_profit: Mapped[float | None] = mapped_column(Numeric(20, 8))
    exit_price: Mapped[float | None] = mapped_column(Numeric(20, 8))
    volume: Mapped[float | None] = mapped_column(Numeric(20, 8))
    net_result: Mapped[float | None] = mapped_column(Numeric(20, 8))
    costs: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)

    trader: Mapped["Trader | None"] = relationship(back_populates="trades")
    strategy: Mapped["Strategy | None"] = relationship(back_populates="trades")
    strategy_version: Mapped["StrategyVersion | None"] = relationship(back_populates="trades")
    evidence_links: Mapped[list["TradeEvidence"]] = relationship(back_populates="trade")
