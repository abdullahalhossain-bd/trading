"""Held-out evaluation for declarative chart-pattern detectors."""

from __future__ import annotations

from typing import Any

from trading_intelligence.video.pattern_detector_runtime import evaluate_pattern_rules


def evaluate_pattern_examples(
    *,
    pattern_id: str,
    pattern_version: int,
    required_features: list[str],
    rules: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    split: str = "holdout",
    minimum_examples_per_class: int = 1,
) -> dict[str, Any]:
    """Evaluate labeled examples without executing generated Python or authorizing trades."""
    if minimum_examples_per_class < 1:
        raise ValueError("minimum_examples_per_class must be positive.")
    selected = [
        item
        for item in examples
        if isinstance(item, dict) and item.get("split", "holdout") == split
    ]
    predictions = []
    true_positive = false_positive = true_negative = false_negative = unknown = 0
    positive_total = negative_total = 0

    for index, example in enumerate(selected):
        expected = example.get("expected_match")
        evidence_ref = example.get("evidence_ref")
        features = example.get("features")
        if (
            type(expected) is not bool
            or not isinstance(evidence_ref, str)
            or not evidence_ref.strip()
            or not isinstance(features, dict)
        ):
            predictions.append(
                {
                    "example_index": index,
                    "evidence_ref": evidence_ref,
                    "status": "invalid_labeled_example",
                    "mismatch_reasons": [{"code": "LABELED_EXAMPLE_SCHEMA_INVALID"}],
                }
            )
            continue

        positive_total += int(expected)
        negative_total += int(not expected)
        result = evaluate_pattern_rules(
            pattern_id=pattern_id,
            pattern_version=pattern_version,
            required_features=required_features,
            rules=rules,
            features=features,
        )
        predicted = result["status"]
        if predicted == "unknown":
            unknown += 1
        elif predicted == "match" and expected:
            true_positive += 1
        elif predicted == "match" and not expected:
            false_positive += 1
        elif predicted == "no_match" and expected:
            false_negative += 1
        elif predicted == "no_match" and not expected:
            true_negative += 1
        predictions.append(
            {
                "example_index": index,
                "evidence_ref": evidence_ref,
                "expected_match": expected,
                "predicted_status": predicted,
                "mismatch_reasons": result["mismatch_reasons"],
            }
        )

    classified = true_positive + false_positive + true_negative + false_negative
    total = len(selected)
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    specificity_denominator = true_negative + false_positive
    sufficient_data = (
        positive_total >= minimum_examples_per_class
        and negative_total >= minimum_examples_per_class
    )
    return {
        "pattern_id": pattern_id,
        "pattern_version": pattern_version,
        "dataset_split": split,
        "evaluation_status": "research_only" if sufficient_data else "insufficient_holdout_data",
        "example_count": total,
        "positive_example_count": positive_total,
        "negative_example_count": negative_total,
        "classified_example_count": classified,
        "unknown_example_count": unknown,
        "coverage": round(classified / total, 4) if total else 0.0,
        "confusion_matrix": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
        },
        "precision": (
            round(true_positive / precision_denominator, 4)
            if precision_denominator
            else None
        ),
        "recall": (
            round(true_positive / recall_denominator, 4) if recall_denominator else None
        ),
        "specificity": (
            round(true_negative / specificity_denominator, 4)
            if specificity_denominator
            else None
        ),
        "accuracy": (
            round((true_positive + true_negative) / classified, 4) if classified else None
        ),
        "false_positive_evidence_refs": [
            item["evidence_ref"]
            for item in predictions
            if item.get("predicted_status") == "match"
            and item.get("expected_match") is False
        ],
        "false_negative_evidence_refs": [
            item["evidence_ref"]
            for item in predictions
            if item.get("predicted_status") == "no_match"
            and item.get("expected_match") is True
        ],
        "predictions": predictions,
        "ground_truth_source": "human_labeled_examples",
        "production_eligible": False,
        "execution_authorized": False,
    }
