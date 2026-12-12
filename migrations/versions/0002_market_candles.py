"""Add normalized persisted market candles."""

import sqlalchemy as sa
from alembic import op

revision = "0002_market_candles"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "market_candles",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("broker", sa.String(64), nullable=False),
        sa.Column("symbol", sa.String(64), nullable=False),
        sa.Column("timeframe", sa.String(8), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("open", sa.Float(), nullable=False),
        sa.Column("high", sa.Float(), nullable=False),
        sa.Column("low", sa.Float(), nullable=False),
        sa.Column("close", sa.Float(), nullable=False),
        sa.Column("tick_volume", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("spread", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("real_volume", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("is_closed", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "source",
            "broker",
            "symbol",
            "timeframe",
            "timestamp",
            name="uq_market_candle_identity",
        ),
    )
    op.create_index(
        "ix_market_candles_symbol_time",
        "market_candles",
        ["symbol", "timeframe", "timestamp"],
    )


def downgrade() -> None:
    op.drop_index("ix_market_candles_symbol_time", table_name="market_candles")
    op.drop_table("market_candles")
