from scripts.recalibrate_price_axis import recalibrate_ledger


def _word(text: str, y: int, confidence: float = 0.6) -> dict:
    return {
        "text": text,
        "confidence": confidence,
        "box": {"left": 1840, "top": y - 10, "width": 60, "height": 20},
    }


def test_recalibrate_ledger_preserves_original_and_adds_review_only_result() -> None:
    ledger = {
        "records": [
            {
                "modality": "ocr",
                "source_id": "frame_000010.jpg",
                "evidence": {
                    "image_width": 1920,
                    "image_height": 1000,
                    "words": [
                        _word("2050.00", 100),
                        _word("2040.00", 400),
                        _word("2030.00", 700),
                    ],
                    "price_axis_calibration": {
                        "status": "rejected",
                        "reason": "old_extractor_result",
                    },
                },
            }
        ]
    }

    updated, summary = recalibrate_ledger(ledger)
    evidence = updated["records"][0]["evidence"]

    assert ledger["records"][0]["evidence"]["price_axis_calibration"]["status"] == "rejected"
    assert evidence["price_axis_calibration_original"]["reason"] == "old_extractor_result"
    assert evidence["price_axis_calibration"]["status"] == "calibrated_needs_visual_review"
    assert evidence["price_axis_calibration"]["quality"]["vertical_coverage"] >= 0.2
    assert summary["new_status_counts"] == {"calibrated_needs_visual_review": 1}


def test_recalibrate_ledger_skips_records_without_stored_words() -> None:
    ledger = {
        "records": [
            {
                "modality": "ocr",
                "source_id": "frame_000001.jpg",
                "evidence": {
                    "image_width": 1920,
                    "image_height": 1080,
                    "words": [],
                    "price_axis_calibration": {"status": "rejected"},
                },
            }
        ]
    }

    updated, summary = recalibrate_ledger(ledger)

    assert updated["records"][0]["evidence"]["price_axis_calibration"]["status"] == (
        "not_recalculated"
    )
    assert summary["skipped_missing_words"] == 1
