from scripts.diagnose_price_axis_candidates import build_report, diagnose_record


def _word(text: str, y: int, *, confidence: float = 0.9, x: int = 930) -> dict:
    return {
        "text": text,
        "confidence": confidence,
        "box": {"left": x, "top": y - 6, "width": 50, "height": 12},
    }


def _record(words: list[dict], *, width: int = 1000, height: int = 500) -> dict:
    return {
        "modality": "ocr",
        "source_id": "frame_000001.jpg",
        "evidence": {
            "words": words,
            "image_width": width,
            "image_height": height,
        },
    }


def test_diagnose_record_explains_right_axis_candidate_stages() -> None:
    result = diagnose_record(
        _record(
            [
                _word("2050.0", 100),
                _word("2045.0", 200),
                _word("2040.0", 300),
                _word("overlay", 350),
                _word("9999.0", 250, x=500),
                _word("2035.0", 400, confidence=0.2),
            ]
        )
    )

    assert result["calibration_status"] == "calibrated_needs_visual_review"
    assert result["stage_counts"]["words_total"] == 6
    assert result["stage_counts"]["numeric_right_axis_candidates"] == 3
    assert result["stage_counts"]["non_numeric_right_axis_text"] == 1
    assert result["stage_counts"]["outside_right_axis_strip"] == 1
    assert result["stage_counts"]["below_confidence"] == 1
    assert len(result["candidate_labels"]) == 3


def test_diagnose_record_reports_missing_axis_labels() -> None:
    result = diagnose_record(
        _record([_word("2050.0", 100), _word("2045.0", 200)])
    )

    assert result["calibration_status"] == "rejected"
    assert result["calibration_reason"] == "fewer_than_three_distinct_axis_labels"
    assert result["stage_counts"]["merged_axis_labels"] == 2


def test_build_report_is_diagnostic_only_and_groups_rejection_samples() -> None:
    report = build_report(
        {
            "records": [
                _record([_word("2050.0", 100), _word("2045.0", 200)]),
                _record([_word("2050.0", 100), _word("2045.0", 200)]),
            ]
        },
        sample_limit=1,
    )

    assert report["status"] == "diagnostic_only"
    assert report["source_ocr_record_count"] == 2
    assert report["rejection_reason_counts"] == {
        "fewer_than_three_distinct_axis_labels": 2
    }
    assert len(
        report["samples_by_rejection_reason"]["fewer_than_three_distinct_axis_labels"]
    ) == 1
    assert "Zone Memory reuse" in report["warning"]



def test_diagnostics_expose_conflicting_ocr_values_on_one_axis_row() -> None:
    result = diagnose_record(
        _record(
            [
                _word("2050.00", 100, confidence=0.61),
                _word("2090.00", 101, confidence=0.59),
                _word("2045.00", 300),
                _word("2040.00", 500),
            ],
            height=600,
        )
    )

    assert result["calibration_reason"] == "fewer_than_three_distinct_axis_labels"
    assert len(result["conflicting_ocr_rows"]) == 1
    assert result["conflicting_ocr_rows"][0]["prices"] == [2050.0, 2090.0]
