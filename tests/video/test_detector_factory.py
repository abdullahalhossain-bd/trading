import importlib.util
import json
from pathlib import Path

import pytest

from trading_intelligence.video.detector_factory import (
    DetectorFactoryError,
    generate_detector_module,
)
from trading_intelligence.video.pattern_registry import (
    append_pattern_definition_version,
    approve_pattern_definition,
    create_pattern_draft,
)


def _approved_registry(path: Path) -> None:
    create_pattern_draft(
        path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )
    append_pattern_definition_version(
        path,
        pattern_id="I-BOS",
        definition="A human-approved internal structure break rule.",
        required_features=["close_price"],
        rules=[{"feature": "close_price", "operator": "gt", "value": 100.0}],
        positive_examples=[{"evidence_ref": "frames/positive.jpg"}],
        negative_examples=[{"evidence_ref": "frames/negative.jpg"}],
        exceptions=["Ignore incomplete candles."],
        authored_by="human",
    )
    approve_pattern_definition(
        path,
        pattern_id="I-BOS",
        version_number=1,
        reviewer="human-reviewer",
        rationale="The rule and labeled evidence were reviewed.",
    )


def test_detector_factory_generates_only_a_deterministic_runtime_wrapper(
    tmp_path: Path,
) -> None:
    registry_path = tmp_path / "registry.json"
    output_dir = tmp_path / "pattern_detectors"
    _approved_registry(registry_path)

    generated = generate_detector_module(
        registry_path,
        output_dir,
        pattern_id="I-BOS",
    )

    module_path = output_dir / "i_bos_v1.py"
    source = module_path.read_text(encoding="utf-8")
    assert generated["status"] == "generated_not_activated"
    assert generated["pattern_version"] == 1
    assert len(generated["sha256"]) == 64
    assert "evaluate_pattern_rules" in source
    assert "exec(" not in source
    assert "subprocess" not in source

    spec = importlib.util.spec_from_file_location("generated_i_bos", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.detect({"close_price": 101})["status"] == "match"
    assert module.detect({"close_price": 99})["status"] == "no_match"

    manifest = json.loads((output_dir / "detector_manifest.json").read_text(encoding="utf-8"))
    assert manifest["detectors"]["I-BOS"]["status"] == "generated_not_activated"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert registry["patterns"]["I-BOS"]["detector"]["status"] == "generated_not_activated"


def test_detector_factory_refuses_unapproved_patterns(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.json"
    create_pattern_draft(
        registry_path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )

    with pytest.raises(DetectorFactoryError, match="human-approved"):
        generate_detector_module(
            registry_path,
            tmp_path / "pattern_detectors",
            pattern_id="I-BOS",
        )
