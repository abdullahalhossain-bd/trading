"""Persist speaker profiles, identity evidence, and recording-local diarization turns."""

import sqlalchemy as sa
from alembic import op

revision = "0006_speaker_identity"
down_revision = "0005_video_sha256_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "speaker_profiles",
        sa.Column("speaker_id", sa.String(length=256), primary_key=True),
        sa.Column("identity_status", sa.String(length=24), nullable=False),
        sa.Column("identity_basis", sa.String(length=64), nullable=False),
        sa.Column(
            "cross_video_link_allowed", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("display_name", sa.String(length=256)),
        sa.Column("creator_uri", sa.String(length=2048)),
        sa.Column("languages", sa.JSON(), nullable=False),
        sa.Column("source_video_ids", sa.JSON(), nullable=False),
        sa.Column("identity_evidence", sa.JSON(), nullable=False),
        sa.Column("teaching_observations", sa.JSON(), nullable=False),
        sa.Column("teaching_style", sa.JSON(), nullable=False),
        sa.Column("profile_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column(
            "profile_status", sa.String(length=32), nullable=False, server_default="needs_review"
        ),
        sa.Column("safety", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_speaker_profiles_status", "speaker_profiles", ["identity_status"])
    op.create_table(
        "speaker_turns",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "video_id", sa.Integer(), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column(
            "speaker_id",
            sa.String(length=256),
            sa.ForeignKey("speaker_profiles.speaker_id"),
            nullable=False,
        ),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("speaker_label", sa.String(length=128), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("language", sa.String(length=32)),
        sa.Column("diarization_confidence", sa.Float()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("video_id", "turn_index", name="uq_speaker_turn_video_index"),
    )
    op.create_index("ix_speaker_turns_speaker_time", "speaker_turns", ["speaker_id", "start_ms"])
    op.create_index("ix_speaker_turns_video_time", "speaker_turns", ["video_id", "start_ms"])
    op.create_table(
        "speaker_identity_evidence",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "speaker_id",
            sa.String(length=256),
            sa.ForeignKey("speaker_profiles.speaker_id"),
            nullable=False,
        ),
        sa.Column(
            "source_video_id",
            sa.Integer(),
            sa.ForeignKey("videos.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("evidence_type", sa.String(length=48), nullable=False),
        sa.Column("value", sa.String(length=512), nullable=False),
        sa.Column("start_ms", sa.Integer()),
        sa.Column("end_ms", sa.Integer()),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("verification_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_speaker_identity_evidence_speaker", "speaker_identity_evidence", ["speaker_id"]
    )
    op.create_index(
        "ix_speaker_identity_evidence_video", "speaker_identity_evidence", ["source_video_id"]
    )


def downgrade() -> None:
    op.drop_index("ix_speaker_identity_evidence_video", table_name="speaker_identity_evidence")
    op.drop_index("ix_speaker_identity_evidence_speaker", table_name="speaker_identity_evidence")
    op.drop_table("speaker_identity_evidence")
    op.drop_index("ix_speaker_turns_video_time", table_name="speaker_turns")
    op.drop_index("ix_speaker_turns_speaker_time", table_name="speaker_turns")
    op.drop_table("speaker_turns")
    op.drop_index("ix_speaker_profiles_status", table_name="speaker_profiles")
    op.drop_table("speaker_profiles")
