"""Unit tests for transcript_postprocessor.py."""

from trading_intelligence.transcript_postprocessor import (
    TranscriptSegment,
    extract_trade_rule,
    normalize_transcript_text,
    process_transcript,
)


def test_terminology_and_timeframe_normalization() -> None:
    raw = (
        "On 15 minute chart, gold usd formed an eye boss and fair value gap "
        "with stop loss at 2640.50"
    )
    norm = normalize_transcript_text(raw)
    assert "15m" in norm
    assert "XAUUSD" in norm
    assert "i-BOS" in norm
    assert "FVG" in norm
    assert "SL" in norm


def test_extract_complete_trade_rule() -> None:
    seg = TranscriptSegment(
        start_sec=120.0,
        end_sec=132.5,
        text=(
            "EUR/USD 1 hour chart: price 1.0850 resistance break korle buy entry "
            "1.0850, stop loss 1.0820, take profit 1.0910"
        ),
    )
    rule = extract_trade_rule(seg)
    assert rule.symbol == "EURUSD"
    assert rule.timeframe == "1h"
    assert rule.action == "BUY"
    assert rule.entry_price == 1.0850
    assert rule.stop_loss == 1.0820
    assert rule.take_profit == 1.0910
    assert "resistance" in rule.setups
    assert rule.flags == []


def test_missing_sl_and_symbol_flagged() -> None:
    seg = TranscriptSegment(
        start_sec=45.0,
        end_sec=52.0,
        text="Wait for MSS on 5 min then sell at 2655",
    )
    rule = extract_trade_rule(seg)
    assert rule.action == "SELL"
    assert "MSS" in rule.setups
    assert "missing_sl" in rule.flags
    assert "missing_symbol" in rule.flags


def test_punctuation_does_not_block_multilingual_terms() -> None:
    norm = normalize_transcript_text("সোনা, স্টপ লস: অপেক্ষা।")
    assert "XAUUSD" in norm
    assert "SL" in norm
    assert "অপেক্ষা" in norm


def test_negation_preserves_later_sell_action() -> None:
    rule = extract_trade_rule(
        TranscriptSegment(
            start_sec=10.0,
            end_sec=20.0,
            text="don't buy, sell instead",
        )
    )
    assert rule.action == "SELL"
    assert rule.condition_type == "negated"


def test_context_carries_across_small_overlap() -> None:
    rules = process_transcript(
        [
            TranscriptSegment(0.0, 10.0, "Gold 15 minute chart"),
            TranscriptSegment(9.5, 18.0, "buy now"),
        ]
    )
    assert rules[1].symbol == "XAUUSD"
    assert rules[1].timeframe == "15m"
