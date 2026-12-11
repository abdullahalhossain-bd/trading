import io
import json
from unittest.mock import patch

import pytest

from trading_intelligence.video.qwen_transcript_intelligence import (
    TranscriptInterpretationUnavailable,
    interpret_transcript_with_ollama,
)


def _response(content: str) -> io.BytesIO:
    events = [
        {"message": {"content": content[: max(1, len(content) // 2)]}, "done": False},
        {"message": {"content": content[max(1, len(content) // 2) :]}, "done": False},
        {"message": {"content": ""}, "done": True},
    ]
    return io.BytesIO(b"".join(json.dumps(event).encode("utf-8") + b"\n" for event in events))


def test_qwen_hypotheses_require_exact_source_quote_and_remain_unverified():
    segments = [{"segment_index": 7, "start_ms": 100, "end_ms": 900, "text": "Buy gold near 4200."}]
    output = {
        "hypotheses": [
            {
                "segment_index": 7,
                "topic": "trade discussion",
                "summary": "Speaker discusses a possible buy idea.",
                "evidence_quote": "Buy gold",
                "uncertainty": "ASR and chart evidence are not independently verified.",
            },
            {
                "segment_index": 7,
                "topic": "invented",
                "summary": "unsupported",
                "evidence_quote": "The speaker entered at 4200",
                "uncertainty": "none",
            },
        ]
    }
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        return_value=_response(json.dumps(output)),
    ) as mocked:
        result = interpret_transcript_with_ollama(segments, base_url="http://localhost:11434")

    payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
    assert payload["stream"] is True
    assert payload["think"] is False
    assert result["hypothesis_count"] == 1
    hypothesis = result["hypotheses"][0]
    assert hypothesis["status"] == "research_only_unverified"
    assert hypothesis["execution_status"] == "unknown"
    assert hypothesis["verification_required"] is True
    assert result["source_transcript_modified"] is False
    assert segments[0]["text"] == "Buy gold near 4200."


def test_qwen_samples_the_full_timeline_evenly_and_respects_character_budget():
    segments = [
        {"segment_index": i, "start_ms": i * 1000, "end_ms": i * 1000 + 500, "text": f"segment-{i}"}
        for i in range(20)
    ]
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        return_value=_response('{"hypotheses": []}'),
    ) as mocked:
        result = interpret_transcript_with_ollama(
            segments,
            base_url="http://localhost:11434",
            max_segments=3,
            max_characters=150,
        )

    payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
    selected = json.loads(payload["messages"][0]["content"].split("\n\n", 1)[1])
    assert result["selected_segment_count"] == 3
    assert result["selected_segment_indices"] == [0, 10, 19]
    assert result["sampling_strategy"] == "even_temporal_coverage"
    assert [item["segment_index"] for item in selected] == [0, 10, 19]
    assert sum(len(item["text"]) for item in selected) <= 150
    assert selected[0]["start_ms"] == 0
    assert selected[-1]["end_ms"] == 19_500


def test_qwen_invalid_response_fails_closed():
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        return_value=_response('{"unexpected": []}'),
    ):
        with pytest.raises(TranscriptInterpretationUnavailable):
            interpret_transcript_with_ollama(
                [{"start_ms": 0, "end_ms": 100, "text": "gold"}],
                base_url="http://localhost:11434",
            )


def test_qwen_stream_without_done_event_fails_closed():
    response = io.BytesIO(
        json.dumps({"message": {"content": '{"hypotheses": []}'}, "done": False}).encode() + b"\n"
    )
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        return_value=response,
    ):
        with pytest.raises(TranscriptInterpretationUnavailable, match="terminal done"):
            interpret_transcript_with_ollama(
                [{"start_ms": 0, "end_ms": 100, "text": "gold"}],
                base_url="http://localhost:11434",
            )


def test_qwen_malformed_ndjson_fails_closed():
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        return_value=io.BytesIO(b"not-json\n"),
    ):
        with pytest.raises(TranscriptInterpretationUnavailable):
            interpret_transcript_with_ollama(
                [{"start_ms": 0, "end_ms": 100, "text": "gold"}],
                base_url="http://localhost:11434",
            )


def test_qwen_skips_empty_transcript_without_network_call():
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen"
    ) as mocked:
        result = interpret_transcript_with_ollama([], base_url="http://localhost:11434")

    mocked.assert_not_called()
    assert result["status"] == "skipped"
