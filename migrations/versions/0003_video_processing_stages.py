"""Add durable stage checkpoints and idempotent video events."""

import sqlalchemy as sa
from alembic import op

revision = "0003_video_processing_stages"
down_revision = "0002_video_processing_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "video_events",
        sa.Column("idempotency_key", sa.String(255), nullable=True),
    )
    op.create_index(
        "uq_video_events_idempotency_key",
        "video_events",
        ["idempotency_key"],
        unique=True,
    )
    op.create_table(
        "video_processing_stages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "job_id",
            sa.Integer(),
            sa.ForeignKey("video_processing_jobs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("stage_name", sa.String(64), nullable=False),
        sa.Column("status", sa.String(24), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("input_fingerprint", sa.String(64), nullable=False),
        sa.Column("output_artifacts", sa.JSON(), nullable=False),
        sa.Column("result_json", sa.JSON(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("last_error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "job_id",
            "stage_name",
            name="uq_video_processing_stage_job_name",
        ),
    )
    op.create_index(
        "ix_video_processing_stages_job_status",
        "video_processing_stages",
        ["job_id", "status"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_video_processing_stages_job_status",
        table_name="video_processing_stages",
    )
    op.drop_table("video_processing_stages")
    op.drop_index("uq_video_events_idempotency_key", table_name="video_events")
    op.drop_column("video_events", "idempotency_key")
