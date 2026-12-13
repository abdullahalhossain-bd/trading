from __future__ import annotations

import json

from trading_intelligence.video import qwen_transcript_intelligence, zone_intelligence


def test_transcript_intelligence_uses_cloud_router_and_keeps_evidence_validation(
    monkeypatch,
) -> None:
    response = {
        "hypotheses": [{
            "segment_index": 4,
            "topic": "trade discussion",
            "summary": "Speaker discusses buying gold.",
            "evidence_quote": "buy gold",
            "uncertainty": "Transcript only; not independently verified.",
        }, {
            "segment_index": 4,
            "topic": "unsupported",
            "summary": "Invented entry.",
            "evidence_quote": "entered at 4200",
            "uncertainty": "unknown",
        }]
    }
    calls = []
    def fake_router(**kwargs):
        calls.append(kwargs)
        content = "```json\n" + json.dumps(response) + "\n```"
        return {
            "provider": "openrouter",
            "model": "test-free-model",
            "content": content,
        }

    monkeypatch.setattr(
        qwen_transcript_intelligence,
        "chat_completion_with_free_fallback",
        fake_router,
    )
    result = qwen_transcript_intelligence.interpret_transcript_with_ollama(
        [
            {
                "segment_index": 4,
                "start_ms": 0,
                "end_ms": 1000,
                "text": "buy gold near support",
            }
        ],
        base_url="http://127.0.0.1:11434",
        backend="cloud",
    )
    assert calls[0]["mode"] == "text"
    assert result["provider"] == "cloud"
    assert result["chunk_results"][0]["llm_provider"] == "openrouter"
    assert result["hypothesis_count"] == 1
    assert result["hypotheses"][0]["evidence_quote"] == "buy gold"
    assert result["source_transcript_modified"] is False


def test_chart_zone_analysis_uses_cloud_router(monkeypatch, tmp_path) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"fake-jpeg")
    expected = {
        "zones": [
            {"kind": "support", "name": "Support", "confidence": 0.9}
        ],
        "chart_context": "Visible horizontal support.",
        "uncertain_items": [],
    }
    monkeypatch.setattr(
        zone_intelligence,
        "detect_line_candidates",
        lambda _path: {"candidate_count": 3, "segments": []},
    )
    calls = []
    def fake_router(**kwargs):
        calls.append(kwargs)
        return {"provider": "gemini", "model": "gemini-test", "content": json.dumps(expected)}
    monkeypatch.setattr(
        zone_intelligence,
        "chat_completion_with_free_fallback",
        fake_router,
    )
    result = zone_intelligence.analyze_frame_zones(
        frame,
        model="unused",
        api_key="",
        backend="cloud",
    )
    assert calls[0]["mode"] == "vision"
    assert result["ai_status"] == "sent_and_completed"
    assert result["ai_provider"] == "gemini"
    assert result["ai_model"] == "gemini-test"
    assert result["zones"] == expected["zones"]
