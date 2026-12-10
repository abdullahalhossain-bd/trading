from trading_intelligence.video.transcript_analysis import analyze_transcript


def test_analyzer_extracts_trading_terms_and_preserves_original_text():
    source = [
        {
            "start_ms": 1000,
            "end_ms": 2500,
            "text": "Buy gold at 4200, stop loss 4190 and take profit 4230",
            "avg_logprob": -0.2,
            "no_speech_prob": 0.01,
            "language": "en",
        }
    ]
    result = analyze_transcript(source)
    segment = result["segments"][0]
    matched = {
        (item["category"], item["matched_text"].lower())
        for item in segment["terminology_candidates"]
    }

    assert ("trade_direction", "buy") in matched
    assert ("instrument", "gold") in matched
    assert ("risk_management", "stop loss") in matched
    assert ("risk_management", "take profit") in matched
    assert [item["text"] for item in segment["numeric_candidates"]] == ["4200", "4190", "4230"]
    assert segment["original_text"] == source[0]["text"]
    assert result["source_preserved"] is True


def test_analyzer_flags_low_confidence_and_does_not_assign_numeric_roles():
    result = analyze_transcript(
        [
            {
                "start_ms": 0,
                "end_ms": 900,
                "text": "SL 4190 BTCUSD",
                "avg_logprob": -1.2,
                "no_speech_prob": 0.6,
            }
        ]
    )
    segment = result["segments"][0]
    assert segment["recognition_quality"] == "review_required"
    assert segment["numeric_candidates"][0]["role"] == "unknown_numeric_mention"
    assert result["review_required_segment_count"] == 1


def test_analyzer_handles_hindi_and_english_terms():
    result = analyze_transcript(
        [{"start_ms": 10, "end_ms": 1000, "text": "सोना buy करो, stop loss लगाओ"}]
    )
    matched = {
        item["matched_text"].lower() for item in result["segments"][0]["terminology_candidates"]
    }
    assert "सोना" in matched
    assert "buy" in matched
    assert "stop loss" in matched


def test_analyzer_skips_invalid_segments_and_limits_input():
    result = analyze_transcript(
        [
            {"start_ms": 10, "end_ms": 5, "text": "invalid"},
            {"start_ms": 0, "end_ms": 100, "text": "gold"},
        ]
    )
    assert result["segment_count"] == 1


def test_analyzer_groups_nearby_trade_mentions_without_assigning_numeric_roles():
    result = analyze_transcript(
        [
            {"start_ms": 1000, "end_ms": 2000, "text": "Buy gold"},
            {"start_ms": 2500, "end_ms": 3500, "text": "entry around 4200"},
            {"start_ms": 4000, "end_ms": 5000, "text": "stop loss 4190"},
        ]
    )

    assert result["analyzer"] == "trading_transcript_lexicon_v2"
    assert result["trade_event_candidate_count"] == 1
    candidate = result["trade_event_candidates"][0]
    assert candidate["evidence_categories"] == [
        "entry_exit",
        "instrument",
        "risk_management",
        "trade_direction",
    ]
    assert candidate["execution_status"] == "unknown"
    assert [item["role"] for item in candidate["numeric_mentions"]] == [
        "unknown_numeric_mention",
        "unknown_numeric_mention",
    ]


def test_analyzer_does_not_merge_mentions_far_apart():
    result = analyze_transcript(
        [
            {"start_ms": 0, "end_ms": 1000, "text": "Buy gold"},
            {"start_ms": 60_000, "end_ms": 61_000, "text": "stop loss"},
        ]
    )

    assert result["trade_event_candidate_count"] == 1
    assert result["trade_event_candidates"][0]["evidence_categories"] == [
        "instrument",
        "trade_direction",
    ]


def test_analyzer_recognizes_extended_smc_ict_terminology():
    result = analyze_transcript(
        [
            {
                "start_ms": 0,
                "end_ms": 5000,
                "text": "i-BOS then MSS after liquidity sweep, displacement, FVG, OB and OTE.",
            }
        ]
    )
    matched = {
        item["matched_text"].casefold()
        for item in result["segments"][0]["terminology_candidates"]
    }

    assert {
        "i-bos",
        "mss",
        "liquidity sweep",
        "sweep",
        "displacement",
        "fvg",
        "ob",
        "ote",
    } <= matched
