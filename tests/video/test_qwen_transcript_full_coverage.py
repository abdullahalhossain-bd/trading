from trading_intelligence.video.qwen_transcript_intelligence import (
    _build_full_coverage_chunks,
    _validate_chunk_hypotheses,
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

    covered = {
        item["segment_index"]
        for chunk in chunks
        for item in chunk
    }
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

    excerpts = [
        item
        for chunk in chunks
        for item in chunk
    ]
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
    valid, schema_valid, invalid_quotes = _validate_chunk_hypotheses(
        hypothesis, source_text
    )

    assert schema_valid is True
    assert invalid_quotes == 0
    assert valid[0]["evidence_quote"] == "price reclaimed the level"
