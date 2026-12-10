"""Create durable video processing job queue."""

import sqlalchemy as sa
from alembic import op

revision = "0002_video_processing_jobs"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "video_processing_jobs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "video_id",
            sa.Integer(),
            sa.ForeignKey("videos.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("pipeline_version", sa.String(64), nullable=False),
        sa.Column("idempotency_key", sa.String(255), nullable=False),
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
        sa.Column("result_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "idempotency_key", name="uq_video_processing_job_idempotency"
        ),
    )
    op.create_index(
        "ix_video_processing_jobs_status_available",
        "video_processing_jobs",
        ["status", "available_at"],
    )
    op.create_index(
        "ix_video_processing_jobs_status_lease",
        "video_processing_jobs",
        ["status", "lease_expires_at"],
    )
    op.create_index(
        "ix_video_processing_jobs_video_created",
        "video_processing_jobs",
        ["video_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_video_processing_jobs_video_created", table_name="video_processing_jobs"
    )
    op.drop_index(
        "ix_video_processing_jobs_status_lease", table_name="video_processing_jobs"
    )
    op.drop_index(
        "ix_video_processing_jobs_status_available", table_name="video_processing_jobs"
    )
    op.drop_table("video_processing_jobs")
