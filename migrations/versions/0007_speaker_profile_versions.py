"""Keep immutable snapshots of each persisted speaker profile version."""

import sqlalchemy as sa
from alembic import op

revision = "0007_speaker_profile_versions"
down_revision = "0006_speaker_identity"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "speaker_profile_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "speaker_id",
            sa.String(length=256),
            sa.ForeignKey("speaker_profiles.speaker_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("profile_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "speaker_id", "version_number", name="uq_speaker_profile_version"
        ),
    )
    op.create_index(
        "ix_speaker_profile_versions_speaker",
        "speaker_profile_versions",
        ["speaker_id", "version_number"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_speaker_profile_versions_speaker",
        table_name="speaker_profile_versions",
    )
    op.drop_table("speaker_profile_versions")
