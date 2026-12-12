import hashlib

import pytest

from trading_intelligence.video.zone_evidence import (
    archive_zone_evidence,
    attach_human_corrections,
)


def test_attach_human_corrections_preserves_original_ai_observation():
    original = {
        "schema_version": "video_zone_evidence_v1",
        "records": [
            {
                "zone_id": "zone-1",
                "price_range": {"low": 1.1, "high": 1.2},
                "confidence": 0.72,
                "review_status": "pending_review",
            }
        ],
    }
    reviews = [
        {
            "event_id": 11,
            "payload": {
                "zone_id": "zone-1",
                "decision": "corrected",
                "review_version": 1,
                "reviewer": "reviewer-a",
                "rationale": "The lower boundary is visibly different.",
                "correction": {"price_range": {"low": 1.12, "high": 1.2}},
                "source_evidence_sha256": "a" * 64,
                "reanalysis_fingerprint": "b" * 64,
            },
        },
        {
            "event_id": 12,
            "payload": {
                "zone_id": "zone-1",
                "decision": "corrected",
                "review_version": 2,
                "reviewer": "reviewer-b",
                "rationale": "Use the later independently checked boundary.",
                "correction": {"price_range": {"low": 1.13, "high": 1.2}},
                "source_evidence_sha256": "c" * 64,
                "reanalysis_fingerprint": "d" * 64,
            },
        },
    ]

    result = attach_human_corrections(
        original,
        reviews,
        pipeline_version="zone-review-v2-d456",
    )

    record = result["records"][0]
    assert record["price_range"] == {"low": 1.1, "high": 1.2}
    assert record["confidence"] == 0.72
    assert record["review_status"] == "correction_reprocessed_needs_approval"
    assert record["human_correction"]["review_event_id"] == 12
    assert record["human_correction"]["review_version"] == 2
    assert record["human_correction"]["correction"]["price_range"]["low"] == 1.13
    assert record["human_correction"]["status"] == "reprocessed_pending_human_approval"
    assert result["reanalysis"]["correction_count"] == 1
    assert original["records"][0]["review_status"] == "pending_review"
    assert "human_correction" not in original["records"][0]


def test_attach_human_corrections_ignores_non_correction_reviews():
    document = {"records": [{"zone_id": "zone-1", "review_status": "pending_review"}]}
    result = attach_human_corrections(
        document,
        [{"event_id": 1, "payload": {"zone_id": "zone-1", "decision": "approved"}}],
        pipeline_version="video-pipeline-v1",
    )

    assert result["records"][0]["review_status"] == "pending_review"
    assert result["reanalysis"] == {
        "pipeline_version": "video-pipeline-v1",
        "correction_count": 0,
        "status": "no_corrections",
        "source_archive_path": None,
    }


def test_attach_human_corrections_requires_pipeline_version():
    with pytest.raises(ValueError, match="pipeline_version"):
        attach_human_corrections({"records": []}, [], pipeline_version="")



def test_archive_zone_evidence_preserves_exact_source_bytes(tmp_path):
    source = tmp_path / "zone_evidence.json"
    source_bytes = b'{ "records": [], "source": "reviewed" }\\n'
    source.write_bytes(source_bytes)
    digest = hashlib.sha256(source_bytes).hexdigest()

    archived = archive_zone_evidence(
        source,
        tmp_path / "versions",
        expected_sha256=digest,
    )

    assert archived.read_bytes() == source_bytes
    source.write_text('{"records": [], "source": "regenerated"}', encoding="utf-8")
    assert archived.read_bytes() == source_bytes

    duplicate = archive_zone_evidence(
        source if hashlib.sha256(source.read_bytes()).hexdigest() == digest else archived,
        tmp_path / "versions",
        expected_sha256=digest,
    )
    assert duplicate == archived


def test_archive_zone_evidence_fails_closed_on_changed_source(tmp_path):
    source = tmp_path / "zone_evidence.json"
    source.write_text('{"records": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="no longer matches"):
        archive_zone_evidence(
            source,
            tmp_path / "versions",
            expected_sha256="a" * 64,
        )


def test_archive_zone_evidence_rejects_invalid_hash(tmp_path):
    source = tmp_path / "zone_evidence.json"
    source.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        archive_zone_evidence(source, tmp_path / "versions", expected_sha256="bad")
