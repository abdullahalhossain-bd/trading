"""Append-only SQLite registry for versioned, human-approved strategy profiles."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class StrategyRegistryError(ValueError):
    """Raised when a strategy profile or approval transition is invalid."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class StrategyRegistry:
    """Persist immutable strategy versions and append-only approval decisions."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS strategy_versions (
                    version_id TEXT PRIMARY KEY,
                    strategy_key TEXT NOT NULL,
                    version_number INTEGER NOT NULL CHECK(version_number > 0),
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    rules_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(strategy_key, version_number)
                );
                CREATE TABLE IF NOT EXISTS strategy_approvals (
                    approval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_id TEXT NOT NULL REFERENCES strategy_versions(version_id),
                    decision TEXT NOT NULL CHECK(decision IN ('approved', 'rejected', 'revoked')),
                    reviewer TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    occurred_at TEXT NOT NULL
                );
                CREATE TRIGGER IF NOT EXISTS strategy_versions_no_update
                BEFORE UPDATE ON strategy_versions
                BEGIN SELECT RAISE(ABORT, 'strategy versions are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS strategy_versions_no_delete
                BEFORE DELETE ON strategy_versions
                BEGIN SELECT RAISE(ABORT, 'strategy versions are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS strategy_approvals_no_update
                BEFORE UPDATE ON strategy_approvals
                BEGIN SELECT RAISE(ABORT, 'approval records are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS strategy_approvals_no_delete
                BEFORE DELETE ON strategy_approvals
                BEGIN SELECT RAISE(ABORT, 'approval records are append-only'); END;
                """
            )

    def create_version(
        self,
        *,
        strategy_key: str,
        version_number: int,
        symbol: str,
        timeframe: str,
        rules: dict[str, Any],
        evidence: dict[str, Any],
    ) -> dict[str, Any]:
        for name, value in (
            ("strategy_key", strategy_key),
            ("symbol", symbol),
            ("timeframe", timeframe),
        ):
            if not isinstance(value, str) or not value.strip():
                raise StrategyRegistryError(f"{name} must be a non-empty string.")
        if type(version_number) is not int or version_number < 1:
            raise StrategyRegistryError("version_number must be a positive integer.")
        if not isinstance(rules, dict) or not isinstance(evidence, dict):
            raise StrategyRegistryError("rules and evidence must be JSON objects.")
        content = {
            "strategy_key": strategy_key,
            "version_number": version_number,
            "symbol": symbol,
            "timeframe": timeframe,
            "rules": rules,
            "evidence": evidence,
        }
        digest = hashlib.sha256(_canonical(content).encode("utf-8")).hexdigest()
        version_id = f"{strategy_key}:{version_number}:{digest[:12]}"
        created_at = datetime.now(UTC).isoformat()
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO strategy_versions
                    (version_id, strategy_key, version_number, symbol, timeframe,
                     rules_json, evidence_json, content_sha256, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        version_id,
                        strategy_key,
                        version_number,
                        symbol,
                        timeframe,
                        _canonical(rules),
                        _canonical(evidence),
                        digest,
                        created_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StrategyRegistryError(
                "Strategy version already exists or violates registry constraints."
            ) from exc
        return self.get_version(version_id)

    def record_decision(
        self,
        version_id: str,
        *,
        decision: str,
        reviewer: str,
        rationale: str,
    ) -> dict[str, Any]:
        if decision not in {"approved", "rejected", "revoked"}:
            raise StrategyRegistryError("decision must be approved, rejected or revoked.")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise StrategyRegistryError("A named human reviewer is required.")
        if not isinstance(rationale, str) or not rationale.strip():
            raise StrategyRegistryError("A non-empty review rationale is required.")
        occurred_at = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM strategy_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if exists is None:
                raise StrategyRegistryError("Unknown strategy version.")
            connection.execute(
                """
                INSERT INTO strategy_approvals
                (version_id, decision, reviewer, rationale, occurred_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (version_id, decision, reviewer.strip(), rationale.strip(), occurred_at),
            )
        return self.get_version(version_id)

    def get_version(self, version_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM strategy_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if row is None:
                raise StrategyRegistryError("Unknown strategy version.")
            approvals = connection.execute(
                """
                SELECT decision, reviewer, rationale, occurred_at
                FROM strategy_approvals WHERE version_id = ?
                ORDER BY approval_id
                """,
                (version_id,),
            ).fetchall()
        latest_decision = approvals[-1]["decision"] if approvals else "pending_review"
        return {
            "version_id": row["version_id"],
            "strategy_key": row["strategy_key"],
            "version_number": row["version_number"],
            "symbol": row["symbol"],
            "timeframe": row["timeframe"],
            "rules": json.loads(row["rules_json"]),
            "evidence": json.loads(row["evidence_json"]),
            "content_sha256": row["content_sha256"],
            "created_at": row["created_at"],
            "approval_status": latest_decision,
            "approvals": [dict(item) for item in approvals],
            "execution_eligible": False,
            "limitations": [
                "Human approval is a governance record, not proof of strategy profitability.",
                "This registry does not connect to broker execution.",
                "A later rejection or revocation supersedes earlier approval for current status.",
            ],
        }

    def verify_registry(self) -> dict[str, Any]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM strategy_versions ORDER BY rowid").fetchall()
            approval_count = connection.execute(
                "SELECT COUNT(*) AS count FROM strategy_approvals"
            ).fetchone()["count"]
        verified = 0
        for row in rows:
            content = {
                "strategy_key": row["strategy_key"],
                "version_number": row["version_number"],
                "symbol": row["symbol"],
                "timeframe": row["timeframe"],
                "rules": json.loads(row["rules_json"]),
                "evidence": json.loads(row["evidence_json"]),
            }
            actual = hashlib.sha256(_canonical(content).encode("utf-8")).hexdigest()
            if actual != row["content_sha256"]:
                return {
                    "valid": False,
                    "verified_versions": verified,
                    "approval_count": approval_count,
                    "failed_version_id": row["version_id"],
                }
            verified += 1
        return {
            "valid": True,
            "verified_versions": verified,
            "approval_count": approval_count,
            "failed_version_id": None,
        }
