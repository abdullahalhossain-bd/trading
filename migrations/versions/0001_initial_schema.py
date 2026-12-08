"""Create initial trader, video, evidence, strategy, trade and audit tables."""

import sqlalchemy as sa
from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "traders",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("display_name", sa.String(160), nullable=False),
        sa.Column("channel_url", sa.String(2048)),
        sa.Column("description", sa.Text()),
        sa.Column("status", sa.String(32), nullable=False, server_default="candidate"),
        sa.Column("is_primary", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_traders_status", "traders", ["status"])

    op.create_table(
        "video_sources",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source_type", sa.String(32), nullable=False),
        sa.Column("source_uri", sa.String(2048), nullable=False, unique=True),
        sa.Column("title", sa.String(512)),
        sa.Column("status", sa.String(32), nullable=False, server_default="registered"),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "videos",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source_id", sa.Integer(), sa.ForeignKey("video_sources.id"), nullable=False),
        sa.Column("trader_id", sa.Integer(), sa.ForeignKey("traders.id")),
        sa.Column("external_id", sa.String(512)),
        sa.Column("title", sa.String(512), nullable=False),
        sa.Column("duration_ms", sa.Integer()),
        sa.Column("recorded_at", sa.DateTime(timezone=True)),
        sa.Column("status", sa.String(32), nullable=False, server_default="registered"),
        sa.Column("storage_uri", sa.String(2048)),
        sa.Column("sha256", sa.String(64)),
        sa.Column("language", sa.String(16)),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("source_id", "external_id", name="uq_videos_source_external"),
    )
    op.create_index("ix_videos_trader_status", "videos", ["trader_id", "status"])

    op.create_table(
        "video_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("video_id", sa.Integer(), sa.ForeignKey("videos.id"), nullable=False),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column("timestamp_ms", sa.Integer(), nullable=False),
        sa.Column("end_timestamp_ms", sa.Integer()),
        sa.Column("description", sa.Text()),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("confidence", sa.Float()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_video_events_video_time", "video_events", ["video_id", "timestamp_ms"])

    op.create_table(
        "evidence",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("video_id", sa.Integer(), sa.ForeignKey("videos.id"), nullable=False),
        sa.Column("video_event_id", sa.Integer(), sa.ForeignKey("video_events.id")),
        sa.Column("evidence_type", sa.String(64), nullable=False),
        sa.Column("source_timestamp_ms", sa.Integer()),
        sa.Column("content_text", sa.Text()),
        sa.Column("artifact_uri", sa.String(2048)),
        sa.Column("sha256", sa.String(64)),
        sa.Column("confidence", sa.Float()),
        sa.Column(
            "verification_status",
            sa.String(32),
            nullable=False,
            server_default="unverified",
        ),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_evidence_video_type", "evidence", ["video_id", "evidence_type"])

    op.create_table(
        "strategies",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("trader_id", sa.Integer(), sa.ForeignKey("traders.id"), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("market", sa.String(32), nullable=False),
        sa.Column("timeframe", sa.String(16)),
        sa.Column("strategy_type", sa.String(64)),
        sa.Column("status", sa.String(32), nullable=False, server_default="learning"),
        sa.Column("description", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_strategies_trader_market", "strategies", ["trader_id", "market"])

    op.create_table(
        "strategy_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("strategy_id", sa.Integer(), sa.ForeignKey("strategies.id"), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("version_kind", sa.String(32), nullable=False, server_default="original"),
        sa.Column("status", sa.String(32), nullable=False, server_default="unverified"),
        sa.Column("rules", sa.JSON(), nullable=False),
        sa.Column("change_summary", sa.Text()),
        sa.Column("evidence_summary", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("strategy_id", "version_number", name="uq_strategy_version_number"),
    )
    op.create_index("ix_strategy_versions_status", "strategy_versions", ["status"])

    op.create_table(
        "trades",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("trader_id", sa.Integer(), sa.ForeignKey("traders.id")),
        sa.Column("strategy_id", sa.Integer(), sa.ForeignKey("strategies.id")),
        sa.Column("strategy_version_id", sa.Integer(), sa.ForeignKey("strategy_versions.id")),
        sa.Column("video_id", sa.Integer(), sa.ForeignKey("videos.id")),
        sa.Column("market", sa.String(32), nullable=False),
        sa.Column("timeframe", sa.String(16)),
        sa.Column("direction", sa.String(16)),
        sa.Column("status", sa.String(32), nullable=False, server_default="reconstructed"),
        sa.Column(
            "verification_status",
            sa.String(32),
            nullable=False,
            server_default="unverified",
        ),
        sa.Column("opened_at", sa.DateTime(timezone=True)),
        sa.Column("closed_at", sa.DateTime(timezone=True)),
        sa.Column("entry_price", sa.Numeric(20, 8)),
        sa.Column("stop_loss", sa.Numeric(20, 8)),
        sa.Column("take_profit", sa.Numeric(20, 8)),
        sa.Column("exit_price", sa.Numeric(20, 8)),
        sa.Column("volume", sa.Numeric(20, 8)),
        sa.Column("net_result", sa.Numeric(20, 8)),
        sa.Column("costs", sa.JSON(), nullable=False),
        sa.Column("notes", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_trades_market_status", "trades", ["market", "status"])
    op.create_index("ix_trades_opened_at", "trades", ["opened_at"])

    op.create_table(
        "trade_evidence",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("trade_id", sa.Integer(), sa.ForeignKey("trades.id"), nullable=False),
        sa.Column("evidence_id", sa.Integer(), sa.ForeignKey("evidence.id"), nullable=False),
        sa.Column("relevance", sa.String(64)),
        sa.Column("notes", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_trade_evidence_trade", "trade_evidence", ["trade_id"])

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor", sa.String(128), nullable=False),
        sa.Column("action", sa.String(128), nullable=False),
        sa.Column("entity_type", sa.String(64), nullable=False),
        sa.Column("entity_id", sa.String(128)),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("previous_hash", sa.String(64)),
        sa.Column("record_hash", sa.String(64)),
        sa.Column("note", sa.Text()),
    )
    op.create_index("ix_audit_logs_entity", "audit_logs", ["entity_type", "entity_id"])


def downgrade() -> None:
    op.drop_index("ix_audit_logs_entity", table_name="audit_logs")
    op.drop_table("audit_logs")
    op.drop_index("ix_trade_evidence_trade", table_name="trade_evidence")
    op.drop_table("trade_evidence")
    op.drop_index("ix_trades_opened_at", table_name="trades")
    op.drop_index("ix_trades_market_status", table_name="trades")
    op.drop_table("trades")
    op.drop_index("ix_strategy_versions_status", table_name="strategy_versions")
    op.drop_table("strategy_versions")
    op.drop_index("ix_strategies_trader_market", table_name="strategies")
    op.drop_table("strategies")
    op.drop_index("ix_evidence_video_type", table_name="evidence")
    op.drop_table("evidence")
    op.drop_index("ix_video_events_video_time", table_name="video_events")
    op.drop_table("video_events")
    op.drop_index("ix_videos_trader_status", table_name="videos")
    op.drop_table("videos")
    op.drop_table("video_sources")
    op.drop_index("ix_traders_status", table_name="traders")
    op.drop_table("traders")
