import scripts.validate_chart_annotations as validator


def valid_document():
    return {
        "schema_version": 1,
        "video_id": "video_3",
        "frames": [
            {
                "frame": "frame_000400.jpg",
                "timestamp_ms": None,
                "annotations": [],
            }
        ],
    }


def test_empty_template_is_valid_and_has_no_eligible_targets():
    document = valid_document()

    assert validator.validate_annotation_document(document) == []
    assert validator.summarize_horizontal_targets(document) == {
        "eligible_horizontal_targets": 0,
        "horizontal_labels_without_measured_y": 0,
        "non_horizontal_labels_excluded": 0,
    }


def test_only_measured_fib_and_manual_levels_are_eligible():
    document = valid_document()
    document["frames"][0]["annotations"] = [
        {"id": "fib", "kind": "fib_level", "ratio": 0.6, "y_normalized": 0.4},
        {"id": "manual", "kind": "manual_horizontal_level", "y_normalized": 0.7},
        {"id": "sweep", "kind": "liquidity_sweep", "y_normalized": 0.2},
        {"id": "unknown-y", "kind": "fib_level", "y_normalized": None},
    ]

    assert validator.validate_annotation_document(document) == []
    assert validator.summarize_horizontal_targets(document) == {
        "eligible_horizontal_targets": 2,
        "horizontal_labels_without_measured_y": 1,
        "non_horizontal_labels_excluded": 1,
    }


def test_rejects_invalid_normalized_values_duplicate_ids_and_bad_evidence():
    document = valid_document()
    document["frames"][0]["annotations"] = [
        {
            "id": "same",
            "kind": "fib_level",
            "y_normalized": 1.2,
            "transcript_evidence": [
                {"start_ms": 200, "end_ms": 100, "text": "sweep"}
            ],
        },
        {"id": "same", "kind": "not-a-kind"},
    ]

    errors = validator.validate_annotation_document(document)

    assert any("y_normalized" in error for error in errors)
    assert any("end_ms must be >= start_ms" in error for error in errors)
    assert any("duplicate id" in error for error in errors)
    assert any("unsupported annotation kind" in error for error in errors)


def test_rejects_bool_as_timestamp_or_normalized_number():
    document = valid_document()
    document["frames"][0]["timestamp_ms"] = True
    document["frames"][0]["annotations"] = [
        {"id": "x", "kind": "wick_extreme", "y_normalized": True}
    ]

    errors = validator.validate_annotation_document(document)

    assert any("timestamp_ms" in error for error in errors)
    assert any("y_normalized" in error for error in errors)


def test_transcript_evidence_is_validated_without_inference():
    document = valid_document()
    document["frames"][0]["annotations"] = [
        {
            "id": "sweep",
            "kind": "liquidity_sweep",
            "direction": "buy_side",
            "review_status": "uncertain",
            "transcript_evidence": [
                {"start_ms": 1000, "end_ms": 1500, "text": "large wick"}
            ],
        }
    ]

    assert validator.validate_annotation_document(document) == []
