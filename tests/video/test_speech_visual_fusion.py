import io
import json
from unittest.mock import patch

from trading_intelligence.video.speech_visual_fusion import (
    reconcile_zone_speech_evidence,
)


def _zone_document() -> dict:
    return {
        "schema_version": "video_zone_evidence_v1",
        "video_id": 3,
        "records": [
            {
                "zone_id": "video-3-event-41",
                "pattern_name": "possible demand",
                "reasoning_summary": "Repeated reaction near the lower boundary.",
                "chart_context": "Price compressed before the reaction.",
                "uncertain_items": ["The lower boundary is partly obscured."],
                "trader_speech_evidence": [
                    {
                        "segment_index": 9,
                        "text": "Price reclaimed the level.",
                    }
                ],
                "trader_speech_hypotheses": [
                    {
                        "segment_index": 9,
                        "topic": "reclaim",
                        "summary": "Speaker says price reclaimed the level.",
                        "evidence_quote": "price reclaimed the level",
                        "uncertainty": "ASR remains unverified.",
                    }
                ],
                "fusion_decision": "not_assessed",
            }
        ],
    }


def _ollama_response(assessment: dict) -> io.BytesIO:
    body = {"message": {"content": json.dumps({"assessments": [assessment]})}}
    return io.BytesIO(json.dumps(body).encode("utf-8"))


def test_speech_visual_fusion_requires_and_records_exact_quotes() -> None:
    document = _zone_document()
    assessment = {
        "zone_id": "video-3-event-41",
        "alignment": "supports_visual",
        "reasoning": "The speaker's reclaim comment is consistent with the visible reaction.",
        "speech_quote": "price reclaimed the level",
        "visual_quote": "Repeated reaction near the lower boundary.",
        "uncertainty": "The chart price scale is not independently verified.",
    }

    with patch(
        "trading_intelligence.video.speech_visual_fusion.urllib.request.urlopen",
        return_value=_ollama_response(assessment),
    ) as mocked:
        result = reconcile_zone_speech_evidence(
            document,
            base_url="http://localhost:11434",
            model="qwen3:14b",
        )

    assert mocked.call_count == 1
    assert result["speech_visual_fusion"]["status"] == "completed"
    record = result["records"][0]
    assert record["fusion_decision"] == "supports_visual"
    assert record["fusion_speech_quote"] == "price reclaimed the level"
    assert record["fusion_visual_quote"] == "Repeated reaction near the lower boundary."
    assert record["fusion_status"] == "research_only_unverified"


def test_speech_visual_fusion_rejects_hallucinated_quotes() -> None:
    document = _zone_document()
    assessment = {
        "zone_id": "video-3-event-41",
        "alignment": "supports_visual",
        "reasoning": "The speaker confirms a demand zone.",
        "speech_quote": "buy now at 1.2345",
        "visual_quote": "Repeated reaction near the lower boundary.",
        "uncertainty": "None.",
    }

    with patch(
        "trading_intelligence.video.speech_visual_fusion.urllib.request.urlopen",
        return_value=_ollama_response(assessment),
    ):
        result = reconcile_zone_speech_evidence(
            document,
            base_url="http://localhost:11434",
            model="qwen3:14b",
        )

    assert result["speech_visual_fusion"]["status"] == "unavailable"
    assert result["records"][0]["fusion_decision"] == "ambiguous"
    assert result["records"][0]["fusion_status"] == "unassessed_invalid_model_evidence"


def test_speech_visual_fusion_skips_model_when_no_speech_hypotheses_exist() -> None:
    document = _zone_document()
    document["records"][0]["trader_speech_hypotheses"] = []

    with patch(
        "trading_intelligence.video.speech_visual_fusion.urllib.request.urlopen"
    ) as mocked:
        result = reconcile_zone_speech_evidence(
            document,
            base_url="http://localhost:11434",
            model="qwen3:14b",
        )

    assert mocked.call_count == 0
    assert result["speech_visual_fusion"]["status"] == "not_required"
    assert result["records"][0]["fusion_decision"] == "no_speech_evidence"


def test_speech_visual_fusion_has_a_per_video_work_budget() -> None:
    document = _zone_document()
    second = dict(document["records"][0])
    second["zone_id"] = "video-3-event-42"
    document["records"].append(second)
    assessment = {
        "zone_id": "video-3-event-41",
        "alignment": "ambiguous",
        "reasoning": "The available speech does not uniquely identify the visual zone.",
        "speech_quote": "",
        "visual_quote": "",
        "uncertainty": "The speaker may refer to another nearby chart level.",
    }

    with patch(
        "trading_intelligence.video.speech_visual_fusion.urllib.request.urlopen",
        return_value=_ollama_response(assessment),
    ) as mocked:
        result = reconcile_zone_speech_evidence(
            document,
            base_url="http://localhost:11434",
            model="qwen3:14b",
            max_zones_per_video=1,
        )

    assert mocked.call_count == 1
    assert result["speech_visual_fusion"]["status"] == "partial"
    assert result["speech_visual_fusion"]["budget_exhausted_zone_ids"] == [
        "video-3-event-42"
    ]
    assert result["records"][1]["fusion_status"] == "budget_exhausted"
