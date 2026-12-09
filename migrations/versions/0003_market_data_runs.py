"""Add market data collection run health records."""

import sqlalchemy as sa
from alembic import op

revision = "0003_market_data_runs"
down_revision = "0002_market_candles"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "market_data_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("broker", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("candles_received", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("candles_upserted", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_market_data_runs_broker_started",
        "market_data_runs",
        ["broker", "started_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_market_data_runs_broker_started", table_name="market_data_runs")
    op.drop_table("market_data_runs")
