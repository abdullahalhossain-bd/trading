from trading_intelligence.video.qwen_transcript_intelligence import (
    _build_full_coverage_chunks,
    _checkpoint_identity,
    _classify_hypothesis_quality,
    _read_checkpoint,
    _timestamp_order_diagnostics,
    _validate_chunk_hypotheses,
    _write_checkpoint,
)


def _segment(index: int, text: str) -> dict:
    return {
        "segment_index": index,
        "start_ms": index * 1000,
        "end_ms": index * 1000 + 900,
        "text": text,
    }


def test_full_coverage_chunking_includes_every_valid_segment() -> None:
    segments = [_segment(index, f"speaker says level {index}") for index in range(205)]

    chunks, source_text, excluded = _build_full_coverage_chunks(
        segments,
        max_segments_per_chunk=40,
        max_characters_per_chunk=12_000,
    )

    covered = {item["segment_index"] for chunk in chunks for item in chunk}
    assert covered == set(range(205))
    assert len(source_text) == 205
    assert excluded == []
    assert len(chunks) > 1


def test_full_coverage_chunking_splits_long_segments_without_losing_text() -> None:
    original = "0123456789" * 35
    segments = [_segment(7, original)]

    chunks, source_text, excluded = _build_full_coverage_chunks(
        segments,
        max_segments_per_chunk=2,
        max_characters_per_chunk=100,
    )

    excerpts = [item for chunk in chunks for item in chunk]
    assert "".join(item["text"] for item in excerpts) == original
    assert all(len(item["text"]) <= 100 for item in excerpts)
    assert all(item["is_partial_segment"] for item in excerpts)
    assert source_text == {7: original}
    assert excluded == []


def test_full_coverage_chunking_reports_invalid_segments() -> None:
    segments = [
        _segment(1, "valid speech"),
        {"segment_index": 2, "start_ms": -1, "end_ms": 5, "text": "bad time"},
        None,
    ]

    chunks, source_text, excluded = _build_full_coverage_chunks(
        segments,
        max_segments_per_chunk=10,
        max_characters_per_chunk=100,
    )

    assert len(chunks) == 1
    assert source_text == {1: "valid speech"}
    assert excluded == [1, 2]


def test_evidence_quote_is_validated_against_full_original_segment() -> None:
    original = "opening range swept, then price reclaimed the level"
    chunks, source_text, _ = _build_full_coverage_chunks(
        [_segment(4, original)],
        max_segments_per_chunk=1,
        max_characters_per_chunk=12,
    )
    assert len(chunks) > 1

    hypothesis = (
        '{"hypotheses":[{"segment_index":4,"topic":"reclaim",'
        '"summary":"Speaker describes a reclaim.",'
        '"evidence_quote":"price reclaimed the level",'
        '"uncertainty":"context not independently verified"}]}'
    )
    valid, schema_valid, invalid_quotes = _validate_chunk_hypotheses(hypothesis, source_text)

    assert schema_valid is True
    assert invalid_quotes == 0
    assert valid[0]["evidence_quote"] == "price reclaimed the level"


def _hypothesis(text: str, uncertainty: str = "Medium") -> dict:
    return {
        "segment_index": 1,
        "topic": "test",
        "summary": "test summary",
        "evidence_quote": text,
        "uncertainty": uncertainty,
        "status": "research_only_unverified",
    }


def test_quality_triage_separates_greeting_from_trading_candidate() -> None:
    greeting = _classify_hypothesis_quality(
        _hypothesis("Hello everyone, welcome to the stream."),
        "Hello everyone, how are you friends? Welcome to the stream guys.",
    )
    trading = _classify_hypothesis_quality(
        _hypothesis("gold on level 4.19 for selling"),
        "Gold on level 4.19 for selling using the SNC concept.",
    )

    assert greeting["quality_status"] == "context_only"
    assert trading["quality_status"] == "candidate"
    assert trading["quality_reason"].endswith("requires_visual_and_market_verification")


def test_quality_triage_abstains_on_ticker_only_and_ambiguous_percentages() -> None:
    ticker = _classify_hypothesis_quality(
        _hypothesis("BTCUSD, BTCUSD, BTCUSD", "Low"),
        "BTCUSD, BTCUSD, BTCUSD,",
    )
    percentages = _classify_hypothesis_quality(
        _hypothesis("10% Conform è 9% Conform è 9%", "High"),
        "10% Conform è 9% Conform è 9%.",
    )

    assert ticker["quality_status"] == "market_reference_only"
    assert percentages["quality_status"] == "abstain"


def test_checkpoint_round_trip_and_identity_mismatch(tmp_path) -> None:
    segments = [_segment(1, "Gold level for selling")]
    identity = _checkpoint_identity(
        segments,
        base_url="http://127.0.0.1:11434",
        model="qwen3:14b",
        max_segments=80,
        max_characters=12_000,
        chunk_segments=40,
        num_predict=4096,
    )
    checkpoint = tmp_path / "qwen-checkpoint.json"
    chunks = [{"status": "completed", "hypotheses": [], "diagnostics": {"chunk_index": 0}}]

    _write_checkpoint(checkpoint, identity, chunks)

    assert _read_checkpoint(checkpoint, identity) == chunks
    assert _read_checkpoint(checkpoint, "different-input") == []


def test_interpreter_resumes_completed_chunks_without_calling_ollama(tmp_path, monkeypatch) -> None:
    import json

    from trading_intelligence.video import qwen_transcript_intelligence as qti

    calls = []

    class FakeOllamaResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def __iter__(self):
            event = {
                "message": {"content": '{"hypotheses":[]}'},
                "done": True,
                "done_reason": "stop",
                "eval_count": 1,
                "eval_duration": 1_000_000_000,
            }
            yield json.dumps(event).encode("utf-8")

    def fake_urlopen(request, timeout):
        calls.append(request)
        return FakeOllamaResponse()

    monkeypatch.setattr(qti.urllib.request, "urlopen", fake_urlopen)
    segments = [
        _segment(0, "Gold is approaching a resistance level."),
        _segment(1, "The speaker discusses a possible selling setup."),
    ]
    checkpoint = tmp_path / "resume-integration.json"
    options = {
        "base_url": "http://ollama.test",
        "model": "qwen3:14b",
        "max_segments": 1,
        "chunk_segments": 1,
        "max_characters": 500,
        "num_predict": 256,
        "max_retries": 0,
        "checkpoint_path": checkpoint,
    }

    first = qti.interpret_transcript_with_ollama(segments, **options)
    assert first["completed_chunk_count"] == 2
    assert first["resumed_chunk_count"] == 0
    assert len(calls) == 2

    second = qti.interpret_transcript_with_ollama(segments, **options)
    assert second["completed_chunk_count"] == 2
    assert second["resumed_chunk_count"] == 2
    assert len(second["chunk_results"]) == 2
    assert all(item["status"] == "completed" for item in second["chunk_results"])
    assert len(calls) == 2


def test_interpreter_retries_only_failed_chunks_after_interruption(tmp_path, monkeypatch) -> None:
    import json
    import urllib.error

    from trading_intelligence.video import qwen_transcript_intelligence as qti

    calls = []

    class FakeOllamaResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def __iter__(self):
            event = {
                "message": {"content": '{"hypotheses":[]}'},
                "done": True,
                "done_reason": "stop",
            }
            yield json.dumps(event).encode("utf-8")

    def fake_urlopen(request, timeout):
        calls.append(request)
        if len(calls) == 2:
            raise urllib.error.URLError("simulated Ollama interruption")
        return FakeOllamaResponse()

    monkeypatch.setattr(qti.urllib.request, "urlopen", fake_urlopen)
    segments = [
        _segment(0, "Gold is approaching a resistance level."),
        _segment(1, "The speaker discusses a possible selling setup."),
    ]
    checkpoint = tmp_path / "interrupted-resume.json"
    options = {
        "base_url": "http://ollama.test",
        "model": "qwen3:14b",
        "max_segments": 1,
        "chunk_segments": 1,
        "max_characters": 500,
        "num_predict": 256,
        "max_retries": 0,
        "checkpoint_path": checkpoint,
    }

    first = qti.interpret_transcript_with_ollama(segments, **options)
    assert first["coverage_status"] == "partial"
    assert first["completed_chunk_count"] == 1
    assert first["failed_chunk_count"] == 1
    assert first["resumed_chunk_count"] == 0
    assert len(calls) == 2

    resumed = qti.interpret_transcript_with_ollama(segments, **options)
    assert resumed["coverage_status"] == "complete"
    assert resumed["completed_chunk_count"] == 2
    assert resumed["failed_chunk_count"] == 0
    assert resumed["resumed_chunk_count"] == 1
    assert len(calls) == 3


def test_full_coverage_preserves_original_order_and_reports_timestamp_anomalies() -> None:
    segments = [
        {
            "segment_index": 322,
            "start_ms": 2_419_650,
            "end_ms": 2_420_000,
            "text": "later source item",
        },
        {
            "segment_index": 323,
            "start_ms": 2_400_000,
            "end_ms": 2_420_140,
            "text": "earlier timestamp",
        },
        {"segment_index": 324, "start_ms": 2_420_200, "end_ms": 2_420_500, "text": "next item"},
    ]
    original_timestamps = [(item["start_ms"], item["end_ms"]) for item in segments]

    diagnostics = _timestamp_order_diagnostics(segments)
    chunks, source_text, excluded = _build_full_coverage_chunks(
        segments,
        max_segments_per_chunk=10,
        max_characters_per_chunk=1_000,
    )
    submitted_order = [item["segment_index"] for chunk in chunks for item in chunk]

    assert submitted_order == [322, 323, 324]
    assert set(source_text) == {322, 323, 324}
    assert excluded == []
    assert diagnostics["ordering_violation_count"] == 1
    assert diagnostics["overlap_count"] == 1
    assert diagnostics["anomaly_segment_indices"] == [322, 323]
    assert diagnostics["timestamp_anomalies"][0]["types"] == (
        "start_time_out_of_order,adjacent_interval_overlap"
    )
    assert [(item["start_ms"], item["end_ms"]) for item in segments] == original_timestamps
