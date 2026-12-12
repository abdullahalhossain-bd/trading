from trading_intelligence.narration_alignment import align_narration_to_chart_events


def test_narration_link_requires_both_keyword_and_time_proximity():
    result = align_narration_to_chart_events(
        [
            {"start_ms": 10000, "end_ms": 12000, "text": "Here we have a bullish BOS."},
            {"start_ms": 30000, "end_ms": 31000, "text": "This is an order block."},
        ],
        [
            {"timestamp_ms": 11000, "event_type": "BOS"},
            {"timestamp_ms": 50000, "event_type": "order_block"},
        ],
    )
    assert result["link_count"] == 1
    assert result["links"][0]["shared_concepts"] == ["BOS"]
    assert result["links"][0]["evidence_status"] == "unverified_cross_modal_link"


def test_narration_link_does_not_create_links_for_temporal_only_match():
    result = align_narration_to_chart_events(
        [{"start_ms": 1000, "end_ms": 2000, "text": "I like this setup."}],
        [{"timestamp_ms": 1500, "event_type": "BOS"}],
    )
    assert result["links"] == []
