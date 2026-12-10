from __future__ import annotations

from scripts.audit_video_evidence_alignment import audit_evidence


def test_audit_reports_ocr_quality_and_frame_overlap_without_claiming_alignment() -> None:
    ledger = {
        "schema_version": "video_observation_ledger_v1",
        "timeline_basis": "video_playback_time",
        "market_time_mapping": "not_established",
        "observation_count": 2,
        "records": [
            {
                "timestamp_ms": 1000,
                "timestamp_basis": "constant_rate_playback_estimate",
                "modality": "ocr",
                "source_id": "frame_000008.jpg",
                "evidence_status": "unverified_observation",
                "evidence": {
                    "raw_text": "BTCUSD",
                    "word_count": 1,
                    "fields": {"price_candidates": ["100.0"]},
                    "price_axis_calibration": {"status": "rejected"},
                },
            },
            {
                "timestamp_ms": 1100,
                "timestamp_basis": "transcript_media_time",
                "modality": "speech",
                "evidence_status": "unverified_observation",
                "evidence": {"text": "BTCUSD"},
            },
        ],
    }
    zones = {
        "schema_version": "video_zone_candidates_v1",
        "status": "research_only",
        "candidate_count": 1,
        "candidates": [
            {
                "frame_index": 7,
                "timestamp_ms": 1000,
                "kind": "horizontal_price_level_candidate",
                "status": "requires_visual_review",
                "confidence": 0.65,
            }
        ],
    }

    report = audit_evidence(ledger, zones)

    assert report["ocr_quality"]["records_with_nonempty_raw_text"] == 1
    assert report["ocr_quality"]["records_with_words"] == 1
    assert report["ocr_quality"]["records_with_price_candidates"] == 1
    assert report["ocr_quality"]["price_axis_calibration_rejected"] == 1
    assert report["frame_identifier_comparison"]["exact_index_overlap_count"] == 0
    assert report["frame_identifier_comparison"]["exact_index_plus_one_overlap_count"] == 1
    assert report["safety"]["cross_modality_alignment_performed"] is False
    assert report["safety"]["zone_reuse_authorized"] is False


def test_audit_handles_empty_observations_and_candidates() -> None:
    report = audit_evidence(
        {"records": [], "observation_count": 0},
        {"candidates": [], "candidate_count": 0},
    )

    assert report["ledger"]["observation_count_actual"] == 0
    assert report["ocr_quality"]["record_count"] == 0
    assert report["zone_candidates"]["candidate_count_actual"] == 0
    assert report["zone_candidates"]["timestamp_range_ms"] is None


def test_audit_does_not_treat_missing_evidence_as_verified() -> None:
    report = audit_evidence(
        {
            "records": [
                {
                    "modality": "ocr",
                    "source_id": "frame_000001.jpg",
                    "evidence_status": "unverified_observation",
                    "evidence": {},
                }
            ]
        },
        {"candidates": []},
    )

    assert report["ocr_quality"]["records_with_nonempty_raw_text"] == 0
    assert report["ocr_quality"]["records_with_words"] == 0
    assert report["safety"]["ground_truth_created"] is False
