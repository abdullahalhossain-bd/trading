import pytest

from trading_intelligence.video.pattern_registry import (
    PatternRegistryError,
    append_pattern_definition_version,
    approve_pattern_definition,
    create_pattern_draft,
    load_pattern_registry,
)


def test_pattern_draft_does_not_invent_definition(tmp_path) -> None:
    path = tmp_path / "registry.json"

    pattern = create_pattern_draft(
        path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )

    assert pattern["definition"] is None
    assert pattern["definition_status"] == "needs_human_definition"
    assert pattern["detector"]["status"] == "not_generated"
    assert pattern["approval"]["status"] == "not_approved"


def test_pattern_definition_is_versioned_and_requires_human_approval(tmp_path) -> None:
    path = tmp_path / "registry.json"
    create_pattern_draft(
        path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )

    version = append_pattern_definition_version(
        path,
        pattern_id="I-BOS",
        definition="A user-authored internal structure break definition.",
        required_features=["confirmed_internal_swing", "candle_close"],
        rules=[
            {"feature": "candle_close", "operator": "eq", "value": True},
        ],
        positive_examples=[{"evidence_ref": "dataset/example-1"}],
        negative_examples=[{"evidence_ref": "dataset/negative-1"}],
        exceptions=["Ignore incomplete candles."],
        authored_by="human",
    )

    registry = load_pattern_registry(path)
    pattern = registry["patterns"]["I-BOS"]
    assert version["version"] == 1
    assert pattern["current_version"] == 1
    assert pattern["approval"]["status"] == "not_approved"
    assert pattern["versions"][0]["approval"]["status"] == "pending_human_approval"


def test_only_current_pattern_version_can_be_approved(tmp_path) -> None:
    path = tmp_path / "registry.json"
    create_pattern_draft(
        path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )
    for definition in ("First definition.", "Revised definition."):
        append_pattern_definition_version(
            path,
            pattern_id="I-BOS",
            definition=definition,
            required_features=["feature"],
            rules=[{"feature": "feature", "operator": "eq", "value": True}],
            positive_examples=[{"evidence_ref": "positive-example"}],
            negative_examples=[{"evidence_ref": "negative-example"}],
            exceptions=[],
            authored_by="human",
        )

    with pytest.raises(PatternRegistryError, match="current pattern version"):
        approve_pattern_definition(
            path,
            pattern_id="I-BOS",
            version_number=1,
            reviewer="reviewer",
            rationale="This older version is not approved.",
        )

    approved = approve_pattern_definition(
        path,
        pattern_id="I-BOS",
        version_number=2,
        reviewer="reviewer",
        rationale="Definition checked against approved examples.",
    )
    registry = load_pattern_registry(path)
    assert approved["approval"]["status"] == "approved"
    assert registry["patterns"]["I-BOS"]["status"] == "approved"


def test_pattern_registry_rejects_empty_definitions(tmp_path) -> None:
    path = tmp_path / "registry.json"
    create_pattern_draft(
        path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )

    with pytest.raises(PatternRegistryError, match="definition"):
        append_pattern_definition_version(
            path,
            pattern_id="I-BOS",
            definition=" ",
            required_features=[],
            positive_examples=[],
            negative_examples=[],
            exceptions=[],
            authored_by="human",
        )


def test_pattern_approval_requires_positive_and_negative_examples(tmp_path) -> None:
    path = tmp_path / "registry.json"
    create_pattern_draft(
        path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )
    append_pattern_definition_version(
        path,
        pattern_id="I-BOS",
        definition="A definition without labeled examples.",
        required_features=["feature"],
        rules=[{"feature": "feature", "operator": "eq", "value": True}],
        positive_examples=[],
        negative_examples=[],
        exceptions=[],
        authored_by="human",
    )

    with pytest.raises(PatternRegistryError, match="positive/negative examples"):
        approve_pattern_definition(
            path,
            pattern_id="I-BOS",
            version_number=1,
            reviewer="reviewer",
            rationale="The examples are not available yet.",
        )


def test_pattern_examples_require_evidence_references(tmp_path) -> None:
    path = tmp_path / "registry.json"
    create_pattern_draft(
        path,
        pattern_id="I-BOS",
        display_name="I-BOS",
        created_by="human",
    )

    with pytest.raises(PatternRegistryError, match="evidence_ref"):
        append_pattern_definition_version(
            path,
            pattern_id="I-BOS",
            definition="An evidence-grounded pattern definition.",
            required_features=["feature"],
            positive_examples=[{"description": "no source link"}],
            negative_examples=[{"evidence_ref": "frames/negative-1.jpg"}],
            exceptions=[],
            authored_by="human",
        )
