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


def test_qwen_input_is_bounded():
    segments = [{"start_ms": i, "end_ms": i + 1, "text": "x" * 100} for i in range(20)]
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

    request = mocked.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))
    prompt = payload["messages"][0]["content"]
    assert result["selected_segment_count"] == 2
    assert len(prompt) < 2_000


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
