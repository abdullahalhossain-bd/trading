"""Create durable YouTube source-download queue."""

import sqlalchemy as sa
from alembic import op

revision = "0009_youtube_download_jobs"
down_revision = "0008_definition_learning"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "youtube_download_jobs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source_url", sa.String(2048), nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="queued"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lease_owner", sa.String(128)),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("last_error", sa.Text()),
        sa.Column("video_id", sa.Integer(), sa.ForeignKey("videos.id", ondelete="SET NULL")),
        sa.Column("result_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("source_url", name="uq_youtube_download_job_source_url"),
    )
    op.create_index(
        "ix_youtube_download_jobs_status_available",
        "youtube_download_jobs",
        ["status", "available_at"],
    )
    op.create_index(
        "ix_youtube_download_jobs_status_lease",
        "youtube_download_jobs",
        ["status", "lease_expires_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_youtube_download_jobs_status_lease", table_name="youtube_download_jobs")
    op.drop_index(
        "ix_youtube_download_jobs_status_available", table_name="youtube_download_jobs"
    )
    op.drop_table("youtube_download_jobs")
