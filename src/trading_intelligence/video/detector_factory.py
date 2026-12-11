"""Generate deterministic Python wrappers for human-approved declarative detectors."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from trading_intelligence.video.pattern_registry import (
    PatternRegistryError,
    load_pattern_registry,
)
from trading_intelligence.video.stage_checkpoints import write_json_atomic


class DetectorFactoryError(ValueError):
    """Raised when detector generation does not satisfy the approval contract."""


def generate_detector_module(
    registry_path: Path,
    output_dir: Path,
    *,
    pattern_id: str,
) -> dict[str, Any]:
    """Generate a deterministic wrapper only from the exact currently approved version.

    No model-authored Python is accepted or executed. The generated file delegates to
    the allowlisted declarative runtime, which returns match/no_match/unknown plus
    explicit mismatch reasons.
    """
    registry = load_pattern_registry(registry_path)
    pattern = registry["patterns"].get(pattern_id)
    if pattern is None:
        raise DetectorFactoryError(f"Pattern {pattern_id} does not exist.")
    version_number = pattern.get("current_version")
    version = next(
        (
            item
            for item in pattern.get("versions", [])
            if item.get("version") == version_number
        ),
        None,
    )
    if (
        pattern.get("status") != "approved"
        or version is None
        or (version.get("approval") or {}).get("status") != "approved"
    ):
        raise DetectorFactoryError("Detector generation requires a human-approved current version.")

    rules = version.get("rules") or []
    required_features = version.get("required_features") or []
    if (
        type(version_number) is not int
        or version_number < 1
        or not rules
        or not required_features
        or not version.get("positive_examples")
        or not version.get("negative_examples")
    ):
        raise DetectorFactoryError("Approved detector version has incomplete machine-readable evidence.")

    allowed_operators = {"eq", "ne", "gt", "gte", "lt", "lte", "between", "contains", "exists"}
    for rule in rules:
        if (
            not isinstance(rule, dict)
            or not isinstance(rule.get("feature"), str)
            or rule["feature"] not in required_features
            or not isinstance(rule.get("operator"), str)
            or rule.get("operator") not in allowed_operators
        ):
            raise DetectorFactoryError("Approved detector contains an invalid declarative rule.")
        if rule["operator"] == "between" and (
            not isinstance(rule.get("value"), list)
            or len(rule["value"]) != 2
            or any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                for value in rule["value"]
            )
        ):
            raise DetectorFactoryError("Approved detector has invalid between bounds.")

    slug = pattern_id.lower().replace("-", "_")
    module_name = f"{slug}_v{version_number}.py"
    output_dir.mkdir(parents=True, exist_ok=True)
    module_path = output_dir / module_name
    resolved_output = output_dir.resolve()
    if resolved_output not in module_path.resolve().parents:
        raise DetectorFactoryError("Generated detector path escaped its output directory.")

    pattern_literal = json.dumps(json.dumps(pattern_id, ensure_ascii=False))
    features_literal = json.dumps(json.dumps(required_features, ensure_ascii=False))
    rules_literal = json.dumps(json.dumps(rules, ensure_ascii=False))
    source = (
        '"""Generated deterministic wrapper; do not edit by hand."""\n\n'
        "import json\n"
        "from typing import Any\n\n"
        "from trading_intelligence.video.pattern_detector_runtime import "
        "evaluate_pattern_rules\n\n"
        f"PATTERN_ID = json.loads({pattern_literal})\n"
        f"PATTERN_VERSION = {int(version_number)}\n"
        f"REQUIRED_FEATURES = json.loads({features_literal})\n"
        f"RULES = json.loads({rules_literal})\n\n"
        "def detect(features: dict[str, Any]) -> dict[str, Any]:\n"
        "    return evaluate_pattern_rules(\n"
        "        pattern_id=PATTERN_ID,\n"
        "        pattern_version=PATTERN_VERSION,\n"
        "        required_features=REQUIRED_FEATURES,\n"
        "        rules=RULES,\n"
        "        features=features,\n"
        "    )\n"
    )
    compile(source, str(module_path), "exec")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{module_path.stem}.",
        suffix=".tmp",
        dir=output_dir,
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(source)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, module_path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise

    module_sha256 = hashlib.sha256(module_path.read_bytes()).hexdigest()
    manifest_path = output_dir / "detector_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DetectorFactoryError("Detector manifest is unreadable.") from exc
    else:
        manifest = {"schema_version": "pattern_detector_manifest_v1", "detectors": {}}
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != "pattern_detector_manifest_v1"
        or not isinstance(manifest.get("detectors"), dict)
    ):
        raise DetectorFactoryError("Detector manifest schema is invalid.")

    manifest["detectors"][pattern_id] = {
        "pattern_id": pattern_id,
        "pattern_version": version_number,
        "module": module_name,
        "sha256": module_sha256,
        "status": "generated_not_activated",
        "execution_mode": "declarative_runtime_only",
        "generated_at": version.get("approval", {}).get("approved_at"),
    }
    write_json_atomic(manifest_path, manifest)

    pattern["detector"] = {
        "status": "generated_not_activated",
        "module_path": module_name,
        "sha256": module_sha256,
        "pattern_version": version_number,
        "last_evaluation": None,
    }
    write_json_atomic(registry_path, registry)
    return manifest["detectors"][pattern_id]
