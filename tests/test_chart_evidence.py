import hashlib
import json

import pytest

from trading_intelligence.video.chart_evidence import (
    ChartEvidenceError,
    persist_chart_evidence,
)


def test_persists_source_hash_and_review_status(tmp_path):
    source = tmp_path / "chart.png"
    source.write_bytes(b"synthetic-chart")
    destination = tmp_path / "evidence" / "run.json"

    result = persist_chart_evidence(
        str(destination),
        source_image_path=str(source),
        geometry={"candidate_count": 2, "status": "needs_review"},
        provenance={"frame_index": 12, "video_timestamp_ms": 12000},
    )

    saved = json.loads(destination.read_text(encoding="utf-8"))
    assert saved["source"]["sha256"] == hashlib.sha256(b"synthetic-chart").hexdigest()
    assert saved["overall_status"] == "needs_review"
    assert saved["evidence_sha256"] == result["evidence_sha256"]
    assert saved["provenance"]["frame_index"] == 12
    assert result["evidence_sha256"]


def test_only_verified_mt5_result_promotes_evidence(tmp_path):
    source = tmp_path / "chart.png"
    source.write_bytes(b"chart")

    result = persist_chart_evidence(
        str(tmp_path / "verified.json"),
        source_image_path=str(source),
        geometry={"status": "needs_review"},
        mt5_verification={"status": "verified", "matched_count": 2, "candidate_count": 2},
    )

    assert result["overall_status"] == "verified"


def test_rejects_missing_source_image(tmp_path):
    with pytest.raises(ChartEvidenceError, match="does not exist"):
        persist_chart_evidence(
            str(tmp_path / "evidence.json"),
            source_image_path=str(tmp_path / "missing.png"),
            geometry={},
        )


def test_rejects_non_finite_evidence_values(tmp_path):
    source = tmp_path / "chart.png"
    source.write_bytes(b"chart")

    with pytest.raises(ChartEvidenceError, match="non-JSON"):
        persist_chart_evidence(
            str(tmp_path / "evidence.json"),
            source_image_path=str(source),
            geometry={"bad_value": float("nan")},
        )


def test_mismatched_mt5_counts_cannot_verify_evidence(tmp_path):
    source = tmp_path / "chart.png"
    source.write_bytes(b"chart")

    result = persist_chart_evidence(
        str(tmp_path / "partial.json"),
        source_image_path=str(source),
        geometry={"status": "needs_review"},
        mt5_verification={"status": "verified", "matched_count": 1, "candidate_count": 2},
    )

    assert result["overall_status"] == "needs_review"
