from pathlib import Path

from trading_intelligence.video.zone_evidence import build_zone_evidence_document


def test_zone_evidence_keeps_frame_hash_reasoning_and_nearby_speech(tmp_path: Path) -> None:
    frame_dir = tmp_path / "processed" / "video_3" / "frames"
    frame_dir.mkdir(parents=True)
    frame = frame_dir / "frame_000012.jpg"
    frame.write_bytes(b"test-frame-bytes")

    document = build_zone_evidence_document(
        video_id=3,
        video_sha256="video-sha",
        zone_events=[
            {
                "event_id": 41,
                "timestamp_ms": 12_000,
                "payload": {
                    "frame_index": 12,
                    "ai_model": "qwen3-vl:8b",
                    "ai_provider": "ollama",
                    "interpretation_status": "unverified_ai_observation",
                    "chart_context": "Price compressed before the reaction.",
                    "uncertain_items": ["The lower boundary is partly obscured."],
                    "geometry_detector": "opencv_hough_line_segments_v1",
                    "geometry_candidate_count": 7,
                    "price_axis_mapping": {"status": "candidate_mapping_requires_visual_review"},
                    "zone": {
                        "kind": "demand",
                        "name": "possible demand",
                        "reasoning_summary": "Repeated reaction near the lower boundary.",
                        "coordinates": {"x1": 0.2, "y1": 0.7, "x2": 0.8, "y2": 0.8},
                        "confidence": 0.72,
                    },
                },
            }
        ],
        frame_dir=frame_dir,
        storage_root=tmp_path,
        transcript_segments=[
            {
                "segment_index": 9,
                "start_ms": 10_000,
                "end_ms": 13_000,
                "text": "This is the demand zone.",
            }
        ],
        transcript_hypotheses=[
            {
                "segment_index": 9,
                "topic": "zone discussion",
                "summary": "Speaker refers to a demand zone.",
                "evidence_quote": "the demand zone",
                "uncertainty": "ASR and intent remain unverified.",
                "status": "research_only_unverified",
            }
        ],
    )

    record = document["records"][0]
    assert document["schema_version"] == "video_zone_evidence_v1"
    assert record["frame_reference"]["status"] == "available"
    assert record["frame_reference"]["path"].endswith("frame_000012.jpg")
    assert len(record["frame_reference"]["sha256"]) == 64
    assert record["reasoning_summary"] == "Repeated reaction near the lower boundary."
    assert record["chart_context"] == "Price compressed before the reaction."
    assert record["uncertain_items"] == ["The lower boundary is partly obscured."]
    assert record["geometry_candidate_count"] == 7
    assert record["price_axis_mapping"]["status"] == (
        "candidate_mapping_requires_visual_review"
    )
    assert record["trader_speech_evidence"][0]["segment_index"] == 9
    assert record["trader_speech_hypotheses"][0]["topic"] == "zone discussion"
    assert record["speech_visual_fusion_status"] == "speech_hypothesis_available"
    assert record["fusion_decision"] == "not_assessed"
    assert record["review_status"] == "pending_review"
    assert record["verification"]["human_approved"] is False
    assert record["verification"]["market_time"] == "not_established"


def test_zone_evidence_does_not_reference_files_outside_storage(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.jpg"
    outside.write_bytes(b"not-inside-storage")
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()

    document = build_zone_evidence_document(
        video_id=1,
        video_sha256=None,
        zone_events=[
            {
                "event_id": 1,
                "timestamp_ms": 0,
                "payload": {
                    "frame_index": 1,
                    "zone": {"kind": "unknown", "name": "uncertain"},
                },
            }
        ],
        frame_dir=frame_dir,
        storage_root=tmp_path,
    )

    reference = document["records"][0]["frame_reference"]
    assert reference["status"] == "missing"
    assert reference["path"] is None
    assert reference["sha256"] is None
