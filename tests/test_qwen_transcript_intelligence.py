import io
import json
from unittest.mock import patch

import pytest

from trading_intelligence.video.qwen_transcript_intelligence import (
    TranscriptInterpretationUnavailable,
    interpret_transcript_with_ollama,
)


def _response(content: str, *, done_reason: str | None = None) -> io.BytesIO:
    terminal = {
        "message": {"content": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 50,
        "eval_count": 10,
        "eval_duration": 1_000_000_000,
        "total_duration": 1_500_000_000,
        "load_duration": 100_000_000,
    }
    if done_reason is not None:
        terminal["done_reason"] = done_reason
    events = [
        {"message": {"content": content[: max(1, len(content) // 2)]}, "done": False},
        {"message": {"content": content[max(1, len(content) // 2) :]}, "done": False},
        terminal,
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


def test_qwen_analyzes_every_transcript_segment_in_bounded_chunks():
    segments = [
        {"segment_index": i, "start_ms": i * 1000, "end_ms": i * 1000 + 500, "text": f"segment-{i}"}
        for i in range(20)
    ]
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        side_effect=[_response('{"hypotheses": []}') for _ in range(7)],
    ) as mocked:
        result = interpret_transcript_with_ollama(
            segments,
            base_url="http://localhost:11434",
            max_segments=3,
            max_characters=150,
        )

    submitted = []
    for call in mocked.call_args_list:
        payload = json.loads(call.args[0].data.decode("utf-8"))
        chunk = json.loads(payload["messages"][0]["content"].split("\n\n", 1)[1])
        assert len(chunk) <= 3
        assert sum(len(item["text"]) for item in chunk) <= 150
        submitted.extend(item["segment_index"] for item in chunk)

    assert mocked.call_count == 7
    assert result["valid_segment_count"] == 20
    assert result["covered_segment_count"] == 20
    assert result["covered_segment_indices"] == list(range(20))
    assert result["coverage_status"] == "complete"
    assert result["sampling_strategy"] == "full_transcript_sequential_chunking"
    assert result["chunk_results"][0]["ollama_eval_count"] == 10
    assert result["chunk_results"][0]["ollama_eval_duration_ns"] == 1_000_000_000
    assert result["chunk_results"][0]["done_reason"] == "stop"
    assert sorted(submitted) == list(range(20))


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
    def incomplete_response(*_args, **_kwargs):
        return io.BytesIO(
            json.dumps({"message": {"content": '{"hypotheses": []}'}, "done": False}).encode()
            + b"\n"
        )

    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        side_effect=incomplete_response,
    ):
        with pytest.raises(TranscriptInterpretationUnavailable, match="terminal done"):
            interpret_transcript_with_ollama(
                [{"start_ms": 0, "end_ms": 100, "text": "gold"}],
                base_url="http://localhost:11434",
            )


def test_qwen_malformed_ndjson_fails_closed():
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        side_effect=lambda *_args, **_kwargs: io.BytesIO(b"not-json\n"),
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


def test_qwen_processes_selected_segments_in_sequential_bounded_chunks():
    segments = [
        {
            "segment_index": i,
            "start_ms": i * 1000,
            "end_ms": i * 1000 + 500,
            "text": f"gold mention {i}",
        }
        for i in range(45)
    ]
    outputs = [
        {
            "hypotheses": [
                {
                    "segment_index": 0,
                    "topic": "instrument mention",
                    "summary": "Speaker mentions gold.",
                    "evidence_quote": "gold mention 0",
                    "uncertainty": "ASR not independently verified.",
                }
            ]
        },
        {
            "hypotheses": [
                {
                    "segment_index": 44,
                    "topic": "instrument mention",
                    "summary": "Speaker mentions gold.",
                    "evidence_quote": "gold mention 44",
                    "uncertainty": "ASR not independently verified.",
                }
            ]
        },
    ]
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        side_effect=[_response(json.dumps(item)) for item in outputs],
    ) as mocked:
        result = interpret_transcript_with_ollama(
            segments,
            base_url="http://localhost:11434",
            max_segments=45,
            max_characters=4500,
            chunk_segments=40,
            timeout_seconds=10,
        )

    assert mocked.call_count == 2
    assert result["status"] == "completed"
    assert result["chunk_count"] == 2
    assert result["completed_chunk_count"] == 2
    assert [item["segment_count"] for item in result["chunk_results"]] == [40, 5]
    assert result["hypothesis_count"] == 2
    assert result["hypotheses"][0]["segment_index"] == 0
    assert result["hypotheses"][1]["segment_index"] == 44
    assert result["source_transcript_modified"] is False


def test_qwen_retries_invalid_schema_once_with_a_larger_output_budget():
    segments = [{"segment_index": 3, "start_ms": 0, "end_ms": 100, "text": "gold setup"}]
    valid = {
        "hypotheses": [
            {
                "segment_index": 3,
                "topic": "instrument",
                "summary": "Speaker mentions gold.",
                "evidence_quote": "gold setup",
                "uncertainty": "Unverified speech.",
            }
        ]
    }
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        side_effect=[_response('{"invalid": []}'), _response(json.dumps(valid))],
    ) as mocked:
        result = interpret_transcript_with_ollama(
            segments,
            base_url="http://localhost:11434",
            num_predict=1024,
            max_retries=1,
        )

    first_payload = json.loads(mocked.call_args_list[0].args[0].data.decode("utf-8"))
    second_payload = json.loads(mocked.call_args_list[1].args[0].data.decode("utf-8"))
    assert first_payload["options"]["num_predict"] == 1024
    assert second_payload["options"]["num_predict"] == 2048
    assert result["status"] == "completed"
    assert result["chunk_results"][0]["attempts"] == 2
    assert result["hypothesis_count"] == 1


def test_qwen_rejects_and_counts_invalid_evidence_quotes():
    segments = [{"segment_index": 2, "start_ms": 0, "end_ms": 100, "text": "gold entry"}]
    output = {
        "hypotheses": [
            {
                "segment_index": 2,
                "topic": "valid",
                "summary": "Mentions gold.",
                "evidence_quote": "gold",
                "uncertainty": "Unverified.",
            },
            {
                "segment_index": 2,
                "topic": "invalid",
                "summary": "Invented quote.",
                "evidence_quote": "entered at 4200",
                "uncertainty": "Unverified.",
            },
        ]
    }
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        return_value=_response(json.dumps(output)),
    ):
        result = interpret_transcript_with_ollama(segments, base_url="http://localhost:11434")

    assert result["hypothesis_count"] == 1
    assert result["invalid_evidence_quote_count"] == 1
    assert result["hypotheses"][0]["evidence_quote"] == "gold"


def test_qwen_retries_when_ollama_reports_output_token_limit():
    segments = [{"segment_index": 9, "start_ms": 0, "end_ms": 100, "text": "gold breakout"}]
    valid = {
        "hypotheses": [
            {
                "segment_index": 9,
                "topic": "market discussion",
                "summary": "Speaker mentions a gold breakout.",
                "evidence_quote": "gold breakout",
                "uncertainty": "Transcript evidence only.",
            }
        ]
    }
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        side_effect=[
            _response(json.dumps(valid), done_reason="length"),
            _response(json.dumps(valid), done_reason="stop"),
        ],
    ) as mocked:
        result = interpret_transcript_with_ollama(
            segments,
            base_url="http://localhost:11434",
            num_predict=1024,
            max_retries=1,
        )

    retry_payload = json.loads(mocked.call_args_list[1].args[0].data.decode("utf-8"))
    assert retry_payload["options"]["num_predict"] == 2048
    assert result["status"] == "completed"
    assert result["chunk_results"][0]["attempts"] == 2
    assert result["hypothesis_count"] == 1


def test_qwen_does_not_mark_split_segment_covered_when_one_excerpt_fails():
    segment = {
        "segment_index": 12,
        "start_ms": 0,
        "end_ms": 1000,
        "text": "a" * 250,
    }
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        side_effect=[
            TimeoutError("first excerpt timed out"),
            _response('{"hypotheses": []}'),
            _response('{"hypotheses": []}'),
        ],
    ):
        result = interpret_transcript_with_ollama(
            [segment],
            base_url="http://localhost:11434",
            max_segments=1,
            max_characters=100,
            max_retries=0,
            timeout_seconds=1,
        )

    assert result["status"] == "partial"
    assert result["coverage_status"] == "partial"
    assert result["covered_segment_count"] == 0
    assert result["failed_segment_indices"] == [12]



def test_qwen_returns_corrected_hinglish_separately_without_mutating_source():
    segments = [{"segment_index": 5, "start_ms": 0, "end_ms": 500, "text": "minor em ess ess"}]
    output = {
        "hypotheses": [],
        "corrected_segments": [{"segment_index": 5, "corrected_text": "M. MSS"}],
    }
    with patch(
        "trading_intelligence.video.qwen_transcript_intelligence.urllib.request.urlopen",
        return_value=_response(json.dumps(output)),
    ) as mocked:
        result = interpret_transcript_with_ollama(segments, base_url="http://localhost:11434")

    prompt = json.loads(mocked.call_args.args[0].data.decode("utf-8"))["messages"][0]["content"]
    assert "corrected_text" in prompt
    assert result["corrected_segments"] == [{
        "segment_index": 5,
        "original_text": "minor em ess ess",
        "corrected_text": "M. MSS",
        "was_corrected": True,
    }]
    assert segments[0]["text"] == "minor em ess ess"
    assert result["source_transcript_modified"] is False
