import sqlite3

import pytest

from trading_intelligence.strategy_registry import StrategyRegistry, StrategyRegistryError


def test_registry_versions_are_immutable_and_require_human_approval(tmp_path):
    registry = StrategyRegistry(tmp_path / "strategies.sqlite3")
    version = registry.create_version(
        strategy_key="xau_sweep_bos",
        version_number=1,
        symbol="XAUUSD",
        timeframe="M5",
        rules={"direction": "bullish", "entry": "next_bar_open"},
        evidence={"video_id": "video-1", "event_ids": [1, 2]},
    )
    assert version["approval_status"] == "pending_review"
    assert version["execution_eligible"] is False
    with pytest.raises(StrategyRegistryError, match="reviewer"):
        registry.record_decision(
            version["version_id"], decision="approved", reviewer="", rationale="Looks good"
        )
    approved = registry.record_decision(
        version["version_id"],
        decision="approved",
        reviewer="human-reviewer",
        rationale="Evidence reviewed against broker OHLC.",
    )
    assert approved["approval_status"] == "approved"
    revoked = registry.record_decision(
        version["version_id"],
        decision="revoked",
        reviewer="human-reviewer",
        rationale="Evidence quality issue found.",
    )
    assert revoked["approval_status"] == "revoked"
    assert registry.verify_registry()["valid"] is True
    with sqlite3.connect(tmp_path / "strategies.sqlite3") as connection:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute(
                "UPDATE strategy_versions SET symbol = 'EURUSD' WHERE version_id = ?",
                (version["version_id"],),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "DELETE FROM strategy_approvals WHERE version_id = ?",
                (version["version_id"],),
            )


def test_registry_rejects_duplicate_version_numbers(tmp_path):
    registry = StrategyRegistry(tmp_path / "strategies.sqlite3")
    registry.create_version(
        strategy_key="s1",
        version_number=1,
        symbol="EURUSD",
        timeframe="M15",
        rules={},
        evidence={},
    )
    with pytest.raises(StrategyRegistryError, match="already exists"):
        registry.create_version(
            strategy_key="s1",
            version_number=1,
            symbol="EURUSD",
            timeframe="M15",
            rules={"changed": True},
            evidence={},
        )


def test_registry_requires_explicit_rationale_and_known_version(tmp_path):
    registry = StrategyRegistry(tmp_path / "strategies.sqlite3")
    with pytest.raises(StrategyRegistryError, match="Unknown"):
        registry.record_decision(
            "missing", decision="approved", reviewer="reviewer", rationale="reviewed"
        )
