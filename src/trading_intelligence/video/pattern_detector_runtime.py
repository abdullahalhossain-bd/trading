"""Safe declarative runtime for approved chart-pattern detector rules."""

from __future__ import annotations

import math
import re
from typing import Any

_FEATURE_PATH = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def _resolve_feature(features: dict[str, Any], path: str) -> tuple[bool, Any]:
    if not isinstance(path, str) or not _FEATURE_PATH.fullmatch(path):
        return False, None
    value: Any = features
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return False, None
        value = value[part]
    return True, value


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(
        float(value)
    )


def _evaluate_rule(
    actual: Any, operator: str, expected: Any
) -> tuple[bool | None, str | None]:
    if not isinstance(operator, str):
        return None, "UNSUPPORTED_OPERATOR"
    if operator == "exists":
        return actual is not None, None
    if operator == "eq":
        return actual == expected, None
    if operator == "ne":
        return actual != expected, None
    if operator in {"gt", "gte", "lt", "lte"}:
        if not _numeric(actual) or not _numeric(expected):
            return None, "FEATURE_TYPE_INVALID"
        return {
            "gt": actual > expected,
            "gte": actual >= expected,
            "lt": actual < expected,
            "lte": actual <= expected,
        }[operator], None
    if operator == "between":
        if (
            not _numeric(actual)
            or not isinstance(expected, list)
            or len(expected) != 2
            or not all(_numeric(value) for value in expected)
        ):
            return None, "FEATURE_TYPE_INVALID"
        low, high = expected
        if low > high:
            return None, "RULE_BOUNDS_INVALID"
        return low <= actual <= high, None
    if operator == "contains":
        if not isinstance(actual, (str, list, tuple, set)):
            return None, "FEATURE_TYPE_INVALID"
        try:
            return expected in actual, None
        except TypeError:
            return None, "FEATURE_TYPE_INVALID"
    return None, "UNSUPPORTED_OPERATOR"


def evaluate_pattern_rules(
    *,
    pattern_id: str,
    pattern_version: int,
    required_features: list[str],
    rules: list[dict[str, Any]],
    features: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate only allowlisted declarative rules; never execute generated Python."""
    if not isinstance(features, dict):
        return {
            "pattern_id": pattern_id,
            "pattern_version": pattern_version,
            "status": "unknown",
            "matched": False,
            "mismatch_reasons": [
                {"code": "FEATURE_BUNDLE_INVALID", "detail": "Features must be a JSON object."}
            ],
        }

    mismatch_reasons: list[dict[str, Any]] = []
    for feature in required_features:
        exists, _ = _resolve_feature(features, feature)
        if not exists:
            mismatch_reasons.append(
                {
                    "code": "REQUIRED_FEATURE_MISSING",
                    "feature": feature,
                    "detail": f"Required feature '{feature}' is missing.",
                }
            )

    failed_rule = False
    unknown_rule = False
    for rule_index, rule in enumerate(rules):
        feature = rule.get("feature")
        operator = rule.get("operator")
        expected = rule.get("value")
        exists, actual = _resolve_feature(features, feature)
        if not exists:
            unknown_rule = True
            if not any(
                item.get("code") == "REQUIRED_FEATURE_MISSING"
                and item.get("feature") == feature
                for item in mismatch_reasons
            ):
                mismatch_reasons.append(
                    {
                        "code": "REQUIRED_FEATURE_MISSING",
                        "feature": feature,
                        "rule_index": rule_index,
                        "detail": f"Rule feature '{feature}' is missing.",
                    }
                )
            continue

        passed, error_code = _evaluate_rule(actual, operator, expected)
        if error_code:
            unknown_rule = True
            mismatch_reasons.append(
                {
                    "code": error_code,
                    "feature": feature,
                    "rule_index": rule_index,
                    "detail": f"Could not safely evaluate {operator} for '{feature}'.",
                }
            )
        elif passed is False:
            failed_rule = True
            mismatch_reasons.append(
                {
                    "code": "RULE_NOT_SATISFIED",
                    "feature": feature,
                    "rule_index": rule_index,
                    "operator": operator,
                    "expected": expected,
                    "actual": actual,
                    "detail": f"Rule {rule_index} was not satisfied.",
                }
            )

    if failed_rule:
        status = "no_match"
    elif unknown_rule or mismatch_reasons:
        status = "unknown"
    else:
        status = "match"
    return {
        "pattern_id": pattern_id,
        "pattern_version": pattern_version,
        "status": status,
        "matched": status == "match",
        "mismatch_reasons": mismatch_reasons,
        "ground_truth": False,
        "execution_authorized": False,
    }
