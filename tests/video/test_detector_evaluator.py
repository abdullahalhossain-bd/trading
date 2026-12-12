from trading_intelligence.video.detector_evaluator import evaluate_pattern_examples


def test_detector_evaluator_reports_holdout_confusion_and_mismatch_refs() -> None:
    examples = [
        {
            "split": "holdout",
            "evidence_ref": "frames/tp.jpg",
            "expected_match": True,
            "features": {"close_price": 101},
        },
        {
            "split": "holdout",
            "evidence_ref": "frames/tn.jpg",
            "expected_match": False,
            "features": {"close_price": 99},
        },
        {
            "split": "holdout",
            "evidence_ref": "frames/fp.jpg",
            "expected_match": False,
            "features": {"close_price": 102},
        },
        {
            "split": "holdout",
            "evidence_ref": "frames/fn.jpg",
            "expected_match": True,
            "features": {"close_price": 98},
        },
        {
            "split": "holdout",
            "evidence_ref": "frames/unknown.jpg",
            "expected_match": True,
            "features": {},
        },
        {
            "split": "train",
            "evidence_ref": "frames/train.jpg",
            "expected_match": True,
            "features": {"close_price": 200},
        },
    ]

    report = evaluate_pattern_examples(
        pattern_id="I-BOS",
        pattern_version=3,
        required_features=["close_price"],
        rules=[{"feature": "close_price", "operator": "gt", "value": 100}],
        examples=examples,
    )

    assert report["evaluation_status"] == "research_only"
    assert report["example_count"] == 5
    assert report["positive_example_count"] == 3
    assert report["negative_example_count"] == 2
    assert report["unknown_example_count"] == 1
    assert report["coverage"] == 0.8
    assert report["confusion_matrix"] == {
        "true_positive": 1,
        "false_positive": 1,
        "true_negative": 1,
        "false_negative": 1,
    }
    assert report["false_positive_evidence_refs"] == ["frames/fp.jpg"]
    assert report["false_negative_evidence_refs"] == ["frames/fn.jpg"]
    assert report["production_eligible"] is False
    assert report["execution_authorized"] is False


def test_detector_evaluator_refuses_to_claim_sufficient_data() -> None:
    report = evaluate_pattern_examples(
        pattern_id="I-BOS",
        pattern_version=1,
        required_features=["close_price"],
        rules=[{"feature": "close_price", "operator": "gt", "value": 100}],
        examples=[
            {
                "split": "holdout",
                "evidence_ref": "frames/positive.jpg",
                "expected_match": True,
                "features": {"close_price": 101},
            }
        ],
        minimum_examples_per_class=2,
    )

    assert report["evaluation_status"] == "insufficient_holdout_data"
    assert report["production_eligible"] is False


def test_detector_evaluator_does_not_treat_unassigned_examples_as_holdout() -> None:
    report = evaluate_pattern_examples(
        pattern_id="I-BOS",
        pattern_version=1,
        required_features=["close_price"],
        rules=[{"feature": "close_price", "operator": "gt", "value": 100}],
        examples=[
            {
                "evidence_ref": "frames/unassigned.jpg",
                "expected_match": True,
                "features": {"close_price": 101},
            }
        ],
    )

    assert report["example_count"] == 0
    assert report["evaluation_status"] == "insufficient_holdout_data"
