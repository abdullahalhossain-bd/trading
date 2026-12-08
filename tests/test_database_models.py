from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from trading_intelligence.database.base import Base
from trading_intelligence.database import models


def test_all_initial_tables_can_be_created() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    table_names = set(inspect(engine).get_table_names())
    assert {
        "traders",
        "video_sources",
        "videos",
        "video_events",
        "evidence",
        "strategies",
        "strategy_versions",
        "trades",
        "trade_evidence",
        "audit_logs",
    }.issubset(table_names)


def test_trader_video_strategy_relationships() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        trader = models.Trader(display_name="Gold Trader", status="candidate")
        source = models.VideoSource(
            source_type="upload",
            source_uri="file:///test/gold-session.mp4",
            metadata_json={"ingest": "test"},
        )
        session.add_all([trader, source])
        session.flush()

        video = models.Video(source_id=source.id, trader_id=trader.id, title="Gold session")
        strategy = models.Strategy(
            trader_id=trader.id,
            name="Original Gold Strategy",
            market="XAUUSD",
        )
        session.add_all([video, strategy])
        session.flush()

        version = models.StrategyVersion(
            strategy_id=strategy.id,
            version_number=1,
            version_kind="original",
            status="unverified",
            rules={"entry": []},
            evidence_summary={},
        )
        session.add(version)
        session.commit()

        assert trader.videos[0].title == "Gold session"
        assert strategy.versions[0].version_kind == "original"
