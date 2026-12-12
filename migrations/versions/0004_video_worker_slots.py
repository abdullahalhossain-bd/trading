"""Create global video worker capacity slots."""

import sqlalchemy as sa
from alembic import op

revision = "0004_video_worker_slots"
down_revision = "0003_video_processing_stages"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "video_worker_slots",
        sa.Column("slot_number", sa.Integer(), primary_key=True),
        sa.Column("lease_owner", sa.String(128)),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
    )
    slots = sa.table(
        "video_worker_slots",
        sa.column("slot_number", sa.Integer()),
        sa.column("lease_owner", sa.String(128)),
        sa.column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.column("heartbeat_at", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        slots,
        [
            {
                "slot_number": slot_number,
                "lease_owner": None,
                "lease_expires_at": None,
                "heartbeat_at": None,
            }
            for slot_number in range(1, 5)
        ],
    )


def downgrade() -> None:
    op.drop_table("video_worker_slots")
