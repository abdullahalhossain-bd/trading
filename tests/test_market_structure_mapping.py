from trading_intelligence.market_structure import analyze_market_structure
from trading_intelligence.market_structure_mapping import build_market_structure_map


def _candles():
    return [
        {
            "timestamp": f"2026-01-01T00:0{index}:00Z",
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
        }
        for index, (open_, high, low, close) in enumerate(
            [
                (8, 10, 6, 8),
                (10, 12, 7, 11),
                (9, 11, 5, 8),
                (11, 14, 8, 13),
                (12, 13, 9, 12),
            ]
        )
    ]


def test_mapping_links_existing_bos_to_its_source_pivot_without_reclassification():
    candles = _candles()
    analysis = analyze_market_structure(candles, left_bars=1, right_bars=1)
    original_breaks = [dict(event) for event in analysis["structure_breaks"]]

    mapped = build_market_structure_map(
        candles,
        analysis["pivots"],
        analysis["structure_breaks"],
    )

    assert mapped["bos_detection_modified"] is False
    assert analysis["structure_breaks"] == original_breaks
    assert mapped["summary"]["BOS_count"] == sum(
        event["event_type"] == "BOS" for event in original_breaks
    )
    for event, link in zip(original_breaks, mapped["structure_break_links"], strict=True):
        assert link["event_type"] == event["event_type"]
        assert link["direction"] == event["direction"]
        assert link["break_index"] == event["break_index"]
        assert link["broken_level"] == event.get("broken_level")
        if event.get("pivot_index") is not None:
            assert link["source_pivot_id"] == (
                f'pivot:high:{event["pivot_index"]}'
                if event["direction"] == "bullish"
                else f'pivot:low:{event["pivot_index"]}'
            )


def test_mapping_keeps_pivot_extreme_time_separate_from_confirmation_time():
    candles = _candles()
    analysis = analyze_market_structure(candles, left_bars=1, right_bars=1)
    mapped = build_market_structure_map(
        candles, analysis["pivots"], analysis["structure_breaks"]
    )
    pivot_node = next(node for node in mapped["nodes"] if node["node_type"] == "swing_pivot")

    assert pivot_node["timestamp"] != pivot_node["available_at_timestamp"]
    assert pivot_node["available_at_index"] > pivot_node["index"]


def test_mapping_creates_ordered_swing_legs_and_chronological_nodes():
    candles = _candles()
    analysis = analyze_market_structure(candles, left_bars=1, right_bars=1)
    mapped = build_market_structure_map(
        candles, analysis["pivots"], analysis["structure_breaks"]
    )

    indices = [node["index"] for node in mapped["nodes"]]
    assert indices == sorted(indices)
    assert mapped["summary"]["swing_leg_count"] == max(
        0, len(analysis["pivots"]) - 1
    )
    assert all(leg["from_index"] < leg["to_index"] for leg in mapped["swing_legs"])
