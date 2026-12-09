import pytest

from trading_intelligence.video.observation_ledger import build_observation_ledger


def test_ledger_merges_modalities_in_playback_order_and_preserves_provenance() -> None:
    result = build_observation_ledger(
        visual_events=[
            {"timestamp_ms": 2000, "event_id": "visual-2", "event_type": "chart_change"}
        ],
        ocr_observations=[
            {
                "timestamp_ms": 1000,
                "timestamp_basis": "source_best_effort_presentation_timestamp",
                "frame": "frame_000002.jpg",
                "raw_text": "XAUUSD M5",
                "mean_word_confidence": 0.91,
            }
        ],
        speech_segments=[{"start_ms": 1000, "end_ms": 1800, "text": "gold on five minute"}],
        transcript_observations=[
            {
                "timestamp_ms": 1000,
                "end_ms": 1800,
                "source_id": "transcript-0",
                "interpretation_status": "unverified_transcript_evidence",
            }
        ],
    )

    assert result["schema_version"] == "video_observation_ledger_v1"
    assert result["timeline_basis"] == "video_playback_time"
    assert result["market_time_mapping"] == "not_established"
    assert result["observation_count"] == 4
    assert [record["modality"] for record in result["records"]] == [
        "speech",
        "transcript_analysis",
        "ocr",
        "visual",
    ]
    assert result["records"][2]["source_id"] == "frame_000002.jpg"
    assert result["records"][2]["timestamp_basis"] == "source_best_effort_presentation_timestamp"
    assert result["records"][2]["quality"] == 0.91
    assert all(
        record["evidence_status"] == "unverified_observation" for record in result["records"]
    )


def test_ledger_rejects_invalid_timestamps() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        build_observation_ledger(visual_events=[{"timestamp_ms": -1}])


def test_ledger_rejects_end_before_start() -> None:
    with pytest.raises(ValueError, match="earlier"):
        build_observation_ledger(
            speech_segments=[{"start_ms": 2000, "end_ms": 1000, "text": "hello"}]
        )


def test_ledger_rejects_non_dictionary_observations() -> None:
    with pytest.raises(ValueError, match="must be a dictionary"):
        build_observation_ledger(visual_events=["not-an-event"])


def test_ledger_empty_input_is_valid() -> None:
    result = build_observation_ledger()
    assert result["observation_count"] == 0
    assert result["records"] == []
