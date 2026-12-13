"""Persist confidence-weighted trader behavior profiles on speakers."""
import sqlalchemy as sa
from alembic import op

revision = "0010_trader_behavior_profile"
down_revision = "0009_youtube_download_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "speaker_profiles",
        sa.Column("trader_behavior_profile", sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
    )


def downgrade() -> None:
    op.drop_column("speaker_profiles", "trader_behavior_profile")
