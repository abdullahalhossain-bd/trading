"""Add tick and gap metrics to market data run records."""

import sqlalchemy as sa
from alembic import op

revision = "0005_market_data_run_metrics"
down_revision = "0004_market_ticks"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "market_data_runs",
        sa.Column("ticks_received", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "market_data_runs",
        sa.Column("ticks_upserted", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "market_data_runs",
        sa.Column("gaps_detected", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("market_data_runs", "gaps_detected")
    op.drop_column("market_data_runs", "ticks_upserted")
    op.drop_column("market_data_runs", "ticks_received")
