"""Persist evidence-backed concept definition candidates and validation history."""

import sqlalchemy as sa
from alembic import op

revision = "0008_definition_learning"
down_revision = "0007_speaker_profile_versions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "definition_candidates",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("concept_key", sa.String(48), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column(
            "source_video_id",
            sa.Integer(),
            sa.ForeignKey("videos.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("source_speaker_id", sa.String(256)),
        sa.Column("status", sa.String(32), nullable=False, server_default="research_candidate"),
        sa.Column("summary", sa.Text(), nullable=False, server_default=""),
        sa.Column("conditions", sa.JSON(), nullable=False),
        sa.Column("exceptions", sa.JSON(), nullable=False),
        sa.Column("dimensions", sa.JSON(), nullable=False),
        sa.Column("evidence_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("definition_hash", sa.String(64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "concept_key",
            "source_video_id",
            "version_number",
            name="uq_definition_candidate_video_version",
        ),
    )
    op.create_index(
        "ix_definition_candidates_concept_status",
        "definition_candidates",
        ["concept_key", "status"],
    )
    op.create_index("ix_definition_candidates_video", "definition_candidates", ["source_video_id"])

    op.create_table(
        "definition_evidence",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "definition_id",
            sa.Integer(),
            sa.ForeignKey("definition_candidates.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "source_video_id",
            sa.Integer(),
            sa.ForeignKey("videos.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("segment_index", sa.Integer(), nullable=False),
        sa.Column("start_ms", sa.Integer()),
        sa.Column("end_ms", sa.Integer()),
        sa.Column("speaker_id", sa.String(256)),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("evidence_kind", sa.String(32), nullable=False),
        sa.Column("dimensions", sa.JSON(), nullable=False),
        sa.Column("chart_event_ids", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "definition_id",
            "source_video_id",
            "segment_index",
            "evidence_kind",
            name="uq_definition_evidence_segment_kind",
        ),
    )
    op.create_index(
        "ix_definition_evidence_video_time", "definition_evidence", ["source_video_id", "start_ms"]
    )

    op.create_table(
        "definition_examples",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "definition_id",
            sa.Integer(),
            sa.ForeignKey("definition_candidates.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "source_video_id",
            sa.Integer(),
            sa.ForeignKey("videos.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("start_ms", sa.Integer()),
        sa.Column("end_ms", sa.Integer()),
        sa.Column("label", sa.String(24), nullable=False),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("observed_conditions", sa.JSON(), nullable=False),
        sa.Column("review_status", sa.String(24), nullable=False, server_default="needs_review"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_definition_examples_definition_label", "definition_examples", ["definition_id", "label"]
    )
    op.create_index(
        "ix_definition_examples_video_time", "definition_examples", ["source_video_id", "start_ms"]
    )

    op.create_table(
        "definition_validation_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "definition_id",
            sa.Integer(),
            sa.ForeignKey("definition_candidates.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("dataset_id", sa.String(128), nullable=False),
        sa.Column("dataset_sha256", sa.String(64), nullable=False),
        sa.Column("timeframe", sa.String(16)),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("positive_count", sa.Integer(), nullable=False),
        sa.Column("negative_count", sa.Integer(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_definition_validation_definition_created",
        "definition_validation_runs",
        ["definition_id", "created_at"],
    )

    op.create_table(
        "definition_approvals",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "definition_id",
            sa.Integer(),
            sa.ForeignKey("definition_candidates.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("reviewer", sa.String(128), nullable=False),
        sa.Column("decision", sa.String(24), nullable=False),
        sa.Column("notes", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("definition_approvals")
    op.drop_index(
        "ix_definition_validation_definition_created", table_name="definition_validation_runs"
    )
    op.drop_table("definition_validation_runs")
    op.drop_index("ix_definition_examples_video_time", table_name="definition_examples")
    op.drop_index("ix_definition_examples_definition_label", table_name="definition_examples")
    op.drop_table("definition_examples")
    op.drop_index("ix_definition_evidence_video_time", table_name="definition_evidence")
    op.drop_table("definition_evidence")
    op.drop_index("ix_definition_candidates_video", table_name="definition_candidates")
    op.drop_index("ix_definition_candidates_concept_status", table_name="definition_candidates")
    op.drop_table("definition_candidates")
