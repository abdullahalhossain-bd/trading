"""Versioned, evidence-first registry for user-defined chart patterns."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_intelligence.video.stage_checkpoints import write_json_atomic

REGISTRY_SCHEMA_VERSION = "pattern_registry_v1"
_PATTERN_ID = re.compile(r"^[A-Z][A-Z0-9_-]{0,63}$")


class PatternRegistryError(ValueError):
    """Raised when a pattern definition or registry transition is invalid."""


def empty_pattern_registry() -> dict[str, Any]:
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "patterns": {},
        "safety": {
            "ai_output_is_not_ground_truth": True,
            "detector_generation_requires_approved_definition": True,
            "detectors_cannot_execute_broker_orders": True,
        },
    }


def load_pattern_registry(path: Path) -> dict[str, Any]:
    import json

    if not path.is_file():
        return empty_pattern_registry()
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PatternRegistryError("Pattern registry is unreadable.") from exc
    if (
        not isinstance(registry, dict)
        or registry.get("schema_version") != REGISTRY_SCHEMA_VERSION
        or not isinstance(registry.get("patterns"), dict)
    ):
        raise PatternRegistryError("Pattern registry schema is invalid.")
    return registry


def create_pattern_draft(
    path: Path,
    *,
    pattern_id: str,
    display_name: str,
    created_by: str,
) -> dict[str, Any]:
    """Create an empty draft without inventing pattern semantics."""
    if not _PATTERN_ID.fullmatch(pattern_id):
        raise PatternRegistryError("pattern_id must be an uppercase stable identifier.")
    if not display_name.strip() or len(display_name) > 160:
        raise PatternRegistryError("display_name must contain 1 to 160 characters.")
    if not created_by.strip() or len(created_by) > 160:
        raise PatternRegistryError("created_by must contain 1 to 160 characters.")

    registry = load_pattern_registry(path)
    if pattern_id in registry["patterns"]:
        raise PatternRegistryError(f"Pattern {pattern_id} already exists.")

    now = datetime.now(UTC).isoformat()
    pattern = {
        "pattern_id": pattern_id,
        "display_name": display_name.strip(),
        "status": "draft",
        "definition_status": "needs_human_definition",
        "current_version": 0,
        "definition": None,
        "required_features": [],
        "rules": [],
        "positive_examples": [],
        "negative_examples": [],
        "exceptions": [],
        "versions": [],
        "detector": {
            "status": "not_generated",
            "module_path": None,
            "last_evaluation": None,
        },
        "approval": {
            "status": "not_approved",
            "approved_by": None,
            "rationale": None,
        },
        "created_by": created_by.strip(),
        "created_at": now,
        "updated_at": now,
    }
    registry["patterns"][pattern_id] = pattern
    write_json_atomic(path, registry)
    return pattern


def append_pattern_definition_version(
    path: Path,
    *,
    pattern_id: str,
    definition: str,
    required_features: list[str],
    positive_examples: list[dict[str, Any]],
    negative_examples: list[dict[str, Any]],
    exceptions: list[str],
    authored_by: str,
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Append a draft definition version; every version requires later human approval."""
    if not definition.strip() or len(definition) > 12_000:
        raise PatternRegistryError("definition must contain 1 to 12000 characters.")
    if not authored_by.strip() or len(authored_by) > 160:
        raise PatternRegistryError("authored_by must contain 1 to 160 characters.")
    if any(not isinstance(item, str) or not item.strip() for item in required_features):
        raise PatternRegistryError("required_features must contain non-empty strings.")
    if any(not isinstance(item, dict) for item in positive_examples + negative_examples):
        raise PatternRegistryError("Pattern examples must be JSON objects.")
    if any(
        not isinstance(item.get("evidence_ref"), str) or not item["evidence_ref"].strip()
        for item in positive_examples + negative_examples
    ):
        raise PatternRegistryError("Every positive/negative example requires an evidence_ref.")
    if any(not isinstance(item, str) or not item.strip() for item in exceptions):
        raise PatternRegistryError("exceptions must contain non-empty strings.")
    normalized_rules = rules or []
    allowed_operators = {"eq", "ne", "gt", "gte", "lt", "lte", "between", "contains", "exists"}
    for rule in normalized_rules:
        if not isinstance(rule, dict):
            raise PatternRegistryError("Every detector rule must be a JSON object.")
        feature = rule.get("feature")
        operator = rule.get("operator")
        if not isinstance(feature, str) or not feature.strip():
            raise PatternRegistryError("Every detector rule requires a feature name.")
        if not isinstance(operator, str) or operator not in allowed_operators:
            raise PatternRegistryError("Detector rule uses an unsupported operator.")
        if feature not in required_features:
            raise PatternRegistryError("Every rule feature must be listed as required_features.")
        if operator == "between" and (
            not isinstance(rule.get("value"), list)
            or len(rule["value"]) != 2
            or any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                for value in rule["value"]
            )
        ):
            raise PatternRegistryError("between rules require two numeric bounds.")

    registry = load_pattern_registry(path)
    pattern = registry["patterns"].get(pattern_id)
    if pattern is None:
        raise PatternRegistryError(f"Pattern {pattern_id} does not exist.")
    version_number = int(pattern.get("current_version", 0)) + 1
    now = datetime.now(UTC).isoformat()
    version = {
        "version": version_number,
        "definition": definition.strip(),
        "required_features": required_features,
        "rules": normalized_rules,
        "positive_examples": positive_examples,
        "negative_examples": negative_examples,
        "exceptions": exceptions,
        "authored_by": authored_by.strip(),
        "created_at": now,
        "approval": {
            "status": "pending_human_approval",
            "approved_by": None,
            "rationale": None,
        },
    }
    pattern["versions"].append(version)
    pattern["current_version"] = version_number
    pattern["definition"] = version["definition"]
    pattern["required_features"] = required_features
    pattern["rules"] = normalized_rules
    pattern["positive_examples"] = positive_examples
    pattern["negative_examples"] = negative_examples
    pattern["exceptions"] = exceptions
    pattern["definition_status"] = "draft_requires_approval"
    pattern["status"] = "draft"
    pattern["approval"] = {
        "status": "not_approved",
        "approved_by": None,
        "rationale": None,
    }
    pattern["updated_at"] = now
    write_json_atomic(path, registry)
    return version


def approve_pattern_definition(
    path: Path,
    *,
    pattern_id: str,
    version_number: int,
    reviewer: str,
    rationale: str,
) -> dict[str, Any]:
    """Approve one exact immutable definition version; never approve an AI-only draft."""
    if not reviewer.strip() or len(reviewer) > 160:
        raise PatternRegistryError("reviewer must contain 1 to 160 characters.")
    if len(rationale.strip()) < 8 or len(rationale) > 4000:
        raise PatternRegistryError("rationale must contain 8 to 4000 characters.")

    registry = load_pattern_registry(path)
    pattern = registry["patterns"].get(pattern_id)
    if pattern is None:
        raise PatternRegistryError(f"Pattern {pattern_id} does not exist.")
    version = next(
        (item for item in pattern["versions"] if item.get("version") == version_number),
        None,
    )
    if version is None:
        raise PatternRegistryError("Pattern definition version does not exist.")
    if version_number != pattern["current_version"]:
        raise PatternRegistryError("Only the current pattern version can be approved.")
    if (
        not pattern.get("definition")
        or not pattern.get("required_features")
        or not pattern.get("rules")
        or not pattern.get("positive_examples")
        or not pattern.get("negative_examples")
    ):
        raise PatternRegistryError(
            (
                "Approval requires a definition, machine rules, required features, "
                "and positive/negative examples."
            ),
        )

    now = datetime.now(UTC).isoformat()
    version["approval"] = {
        "status": "approved",
        "approved_by": reviewer.strip(),
        "rationale": rationale.strip(),
        "approved_at": now,
    }
    pattern["approval"] = version["approval"]
    pattern["status"] = "approved"
    pattern["definition_status"] = "human_approved"
    pattern["updated_at"] = now
    write_json_atomic(path, registry)
    return version
