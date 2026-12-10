from trading_intelligence.video.knowledge_context import (
    build_knowledge_context,
    match_knowledge_concepts,
)
from trading_intelligence.video.strategy_research import build_strategy_research_report


def test_knowledge_library_recognizes_smc_ict_concepts_with_evidence_rules():
    matches = match_knowledge_concepts(
        "We saw a sell-side liquidity sweep, displacement, MSS and bullish FVG."
    )
    concepts = {item["concept_id"]: item for item in matches}

    assert {"LIQUIDITY_SWEEP", "DISPLACEMENT", "MSS", "FVG"} <= set(concepts)
    assert "close back across pool" in " ".join(
        concepts["LIQUIDITY_SWEEP"]["required_evidence"]
    )
    assert concepts["MSS"]["status"] == "knowledge_reference_only"


def test_short_aliases_match_as_words_not_inside_other_words():
    assert match_knowledge_concepts("OB and i-BOS") == [
        item
        for item in match_knowledge_concepts("OB and i-BOS")
        if item["concept_id"] in {"ORDER_BLOCK", "I_BOS"}
    ]
    assert match_knowledge_concepts("hobby object") == []


def test_knowledge_context_links_nearby_frame_without_claiming_confirmation():
    result = build_knowledge_context(
        [
            {
                "segment_index": 2,
                "start_ms": 10_000,
                "end_ms": 12_000,
                "text": "Price takes sell-side liquidity then makes MSS.",
                "recognition_quality": "unscored_or_acceptable",
            }
        ],
        [
            {
                "modality": "ocr",
                "source_id": "frame_000100.jpg",
                "timestamp_ms": 13_000,
                "evidence_status": "unverified_observation",
                "evidence": {"frame": "frame_000100.jpg"},
            },
            {
                "modality": "visual",
                "source_id": "frame_000300.jpg",
                "timestamp_ms": 30_000,
                "evidence_status": "unverified_observation",
                "evidence": {"frame": "frame_000300.jpg"},
            },
        ],
    )

    segment = result["segments"][0]
    assert {item["concept_id"] for item in segment["concepts"]} == {
        "LIQUIDITY_SWEEP",
        "MSS",
    }
    assert len(segment["nearby_visual_evidence"]) == 1
    assert segment["corroboration_status"] == "temporally_near_unverified_visual_evidence"
    assert segment["interpretation_status"] == "research_only_unverified"


def test_video_strategy_report_includes_knowledge_context_and_nearby_frames():
    report = build_strategy_research_report(
        {
            "records": [
                {
                    "modality": "speech",
                    "timestamp_ms": 1000,
                    "end_ms": 2000,
                    "evidence": {"text": "We got a BOS after the sweep."},
                },
                {
                    "modality": "visual",
                    "timestamp_ms": 2500,
                    "source_id": "frame_000010.jpg",
                    "evidence_status": "unverified_observation",
                    "evidence": {"frame": "frame_000010.jpg", "zone": {"kind": "unknown"}},
                },
            ]
        },
        video_id=7,
    )

    knowledge = report["trading_knowledge"]
    assert knowledge["source"] == "project_owned_trading_knowledge"
    assert knowledge["concept_mention_count"] == 2
    assert knowledge["segments"][0]["nearby_visual_evidence"][0]["source_id"] == (
        "frame_000010.jpg"
    )
    assert report["safety"]["live_execution_enabled"] is False
