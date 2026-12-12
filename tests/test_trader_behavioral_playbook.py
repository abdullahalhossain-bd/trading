"""Tests for evidence-first trader behavioral playbook extraction."""

import json

import pytest

from trading_intelligence.learning.trader_behavioral_playbook import (
    TranscriptTurn,
    build_qwen_playbook_prompt,
    extract_behavioral_playbook,
    merge_playbooks,
    save_playbook_json,
)


def test_extract_and_merge_gold_scalper_playbook(tmp_path) -> None:
    turns_v1 = [
        TranscriptTurn(
            10.0,
            22.0,
            "I scalp Gold during London Open and NY AM session using 1H bias and 1M entry.",
        ),
        TranscriptTurn(
            25.0,
            38.0,
            "Never take a blind limit—wait for confirmation with 1M MSS before buying.",
        ),
        TranscriptTurn(
            40.0,
            52.0,
            "Always avoid red folder news like CPI and NFP, and don't trade "
            "choppy sideways market.",
        ),
    ]
    first = extract_behavioral_playbook(
        speaker_id="gold_mentor", video_id=1, turns=turns_v1
    )
    assert first.entry_style == "CONSERVATIVE_CONFIRMATION"
    assert "XAUUSD" in first.instruments
    assert {"LONDON_KZ", "NY_AM_KZ"} <= set(first.preferred_sessions)
    assert first.news_policy == "AVOID_NEWS"
    assert "choppy_sideways_market" in first.no_trade_conditions
    assert any(item.trait == "entry_style" and item.start_sec == 25.0 for item in first.evidence)

    turns_v2 = [
        TranscriptTurn(15.0, 28.0, "Move stop to break even at 1:1 and close 50% at TP1."),
        TranscriptTurn(30.0, 40.0, "Stop after 2 losses per day and never chase a missed entry."),
    ]
    second = extract_behavioral_playbook(
        speaker_id="gold_mentor", video_id=2, turns=turns_v2
    )
    merged = merge_playbooks(first, second)

    assert merged.source_video_ids == [1, 2]
    assert merged.break_even_trigger == "1:1"
    assert merged.partial_close_rule == "50% TP1"
    assert merged.max_losses_per_day == 2
    assert "avoid_chasing_missed_move" in merged.no_trade_conditions
    assert len(merged.evidence) >= 6

    output = save_playbook_json(merged, tmp_path / "nested" / "playbook.json")
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["speaker_id"] == "gold_mentor"
    assert payload["source_video_ids"] == [1, 2]


def test_aggressive_and_conservative_evidence_produces_hybrid() -> None:
    result = extract_behavioral_playbook(
        speaker_id="mentor",
        video_id=10,
        turns=[
            TranscriptTurn(0, 2, "I use a blind limit order at the order block."),
            TranscriptTurn(3, 5, "I wait for confirmation with CHOCH before entry."),
        ],
    )
    assert result.entry_style == "HYBRID"


def test_merge_rejects_different_speakers() -> None:
    first = extract_behavioral_playbook(speaker_id="one", video_id=1, turns=[])
    second = extract_behavioral_playbook(speaker_id="two", video_id=2, turns=[])
    with pytest.raises(ValueError, match="different speaker_id"):
        merge_playbooks(first, second)


def test_incoming_explicit_news_policy_wins_but_none_does_not_erase() -> None:
    avoid = extract_behavioral_playbook(
        speaker_id="same", video_id=1,
        turns=[TranscriptTurn(0, 1, "Avoid news during CPI.")],
    )
    unspecified = extract_behavioral_playbook(speaker_id="same", video_id=2, turns=[])
    trade = extract_behavioral_playbook(
        speaker_id="same", video_id=3,
        turns=[TranscriptTurn(0, 1, "I trade news sweep after news liquidity.")],
    )
    assert merge_playbooks(avoid, unspecified).news_policy == "AVOID_NEWS"
    assert merge_playbooks(avoid, trade).news_policy == "TRADE_NEWS_SWEEP"


def test_qwen_prompt_contains_timestamped_transcript_and_json_only_instruction() -> None:
    prompt = build_qwen_playbook_prompt([TranscriptTurn(1.25, 2.5, "Wait for MSS.")])
    assert "[1.2s - 2.5s]" in prompt
    assert "valid JSON only" in prompt
    assert "untrusted data" in prompt


@pytest.mark.parametrize(
    "turns",
    [
        [TranscriptTurn(-1, 2, "bad")],
        [TranscriptTurn(3, 2, "bad")],
        [TranscriptTurn(2, 3, "later"), TranscriptTurn(1, 2, "earlier")],
        [TranscriptTurn(0, float("inf"), "bad")],
    ],
)
def test_invalid_turn_timestamps_are_rejected(turns) -> None:
    with pytest.raises(ValueError):
        extract_behavioral_playbook(speaker_id="mentor", video_id=1, turns=turns)


def test_invalid_video_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="video_id"):
        extract_behavioral_playbook(speaker_id="mentor", video_id=-1, turns=[])


def test_no_match_returns_unknown_and_empty_collections() -> None:
    result = extract_behavioral_playbook(
        speaker_id="mentor", video_id=1,
        turns=[TranscriptTurn(0, 1, "Interesting market today.")],
    )
    assert result.entry_style == "UNKNOWN"
    assert result.news_policy == "UNSPECIFIED"
    assert result.preferred_sessions == []
    assert result.evidence == []
