"""Index video checksums for content deduplication."""

from alembic import op

revision = "0005_video_sha256_index"
down_revision = "0004_video_worker_slots"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_videos_sha256", "videos", ["sha256"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_videos_sha256", table_name="videos")
