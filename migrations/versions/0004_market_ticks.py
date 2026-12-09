"""Add deduplicated raw market tick storage."""

import sqlalchemy as sa
from alembic import op

revision = "0004_market_ticks"
down_revision = "0003_market_data_runs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "market_ticks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("broker", sa.String(64), nullable=False),
        sa.Column("symbol", sa.String(64), nullable=False),
        sa.Column("timestamp_ms", sa.BigInteger(), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("bid", sa.Float(), nullable=False),
        sa.Column("ask", sa.Float(), nullable=False),
        sa.Column("last", sa.Float(), nullable=False),
        sa.Column("volume", sa.Float(), nullable=False, server_default="0"),
        sa.Column("volume_real", sa.Float(), nullable=False, server_default="0"),
        sa.Column("flags", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "source", "broker", "symbol", "fingerprint", name="uq_market_tick_identity"
        ),
    )
    op.create_index(
        "ix_market_ticks_symbol_time", "market_ticks", ["symbol", "timestamp_ms"]
    )


def downgrade() -> None:
    op.drop_index("ix_market_ticks_symbol_time", table_name="market_ticks")
    op.drop_table("market_ticks")
