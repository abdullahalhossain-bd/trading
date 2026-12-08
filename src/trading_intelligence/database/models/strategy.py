from typing import TYPE_CHECKING

from sqlalchemy import JSON, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from trading_intelligence.database.base import Base
from trading_intelligence.database.models.mixins import TimestampMixin

if TYPE_CHECKING:
    from trading_intelligence.database.models.trade import Trade
    from trading_intelligence.database.models.trader import Trader


class Strategy(TimestampMixin, Base):
    __tablename__ = "strategies"
    __table_args__ = (Index("ix_strategies_trader_market", "trader_id", "market"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    trader_id: Mapped[int] = mapped_column(ForeignKey("traders.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    market: Mapped[str] = mapped_column(String(32), nullable=False)
    timeframe: Mapped[str | None] = mapped_column(String(16))
    strategy_type: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default="learning", nullable=False)
    description: Mapped[str | None] = mapped_column(Text)

    trader: Mapped["Trader"] = relationship(back_populates="strategies")
    versions: Mapped[list["StrategyVersion"]] = relationship(back_populates="strategy")
    trades: Mapped[list["Trade"]] = relationship(back_populates="strategy")


class StrategyVersion(TimestampMixin, Base):
    __tablename__ = "strategy_versions"
    __table_args__ = (
        UniqueConstraint("strategy_id", "version_number", name="uq_strategy_version_number"),
        Index("ix_strategy_versions_status", "status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    strategy_id: Mapped[int] = mapped_column(ForeignKey("strategies.id"), nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    version_kind: Mapped[str] = mapped_column(String(32), default="original", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="unverified", nullable=False)
    rules: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    change_summary: Mapped[str | None] = mapped_column(Text)
    evidence_summary: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    strategy: Mapped["Strategy"] = relationship(back_populates="versions")
    trades: Mapped[list["Trade"]] = relationship(back_populates="strategy_version")
