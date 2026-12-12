"""Unit tests for breaker_mitigation_blocks.py."""

import pytest

from trading_intelligence.breaker_mitigation_blocks import (
    OrderBlockInput,
    detect_breaker_and_mitigation_blocks,
)


def test_bullish_breaker_block_with_sweep_and_retest() -> None:
    candles = [
        {"open": 102, "high": 103, "low": 99, "close": 100},
        {"open": 100, "high": 101, "low": 98, "close": 98.5},
        {"open": 98.5, "high": 103, "low": 98, "close": 102.5},
        {"open": 102.5, "high": 103, "low": 100.5, "close": 102},
    ]
    obs = [OrderBlockInput(1, "BEARISH_OB", 98.0, 101.0, True)]

    events = detect_breaker_and_mitigation_blocks(candles, obs)

    assert len(events) == 1
    event = events[0]
    assert event.block_type == "BREAKER_BLOCK"
    assert event.polarity == "BULLISH"
    assert event.break_index == 2
    assert event.retested is True
    assert event.retest_index == 3


def test_bearish_mitigation_block_without_sweep() -> None:
    candles = [
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 101.5, "low": 97, "close": 97.5},
        {"open": 97.5, "high": 99.5, "low": 97, "close": 98.0},
    ]
    obs = [OrderBlockInput(0, "BULLISH_OB", 99.0, 102.0, False)]

    events = detect_breaker_and_mitigation_blocks(candles, obs)

    assert len(events) == 1
    assert events[0].block_type == "MITIGATION_BLOCK"
    assert events[0].polarity == "BEARISH"
    assert events[0].retested is True
    assert events[0].retest_index == 2


def test_wick_through_without_body_close_does_not_flip_block() -> None:
    candles = [
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 102, "low": 97, "close": 100},
    ]
    obs = [OrderBlockInput(0, "BULLISH_OB", 99.0, 102.0, False)]

    assert detect_breaker_and_mitigation_blocks(candles, obs) == []


def test_break_without_retest_is_reported() -> None:
    candles = [
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 98, "high": 99, "low": 96, "close": 97},
    ]
    obs = [OrderBlockInput(0, "BULLISH_OB", 99.0, 102.0, True)]

    event = detect_breaker_and_mitigation_blocks(candles, obs)[0]
    assert event.retested is False
    assert event.retest_index is None


@pytest.mark.parametrize(
    "ob",
    [
        OrderBlockInput(-1, "BULLISH_OB", 99, 102, False),
        OrderBlockInput(0, "BULLISH_OB", 102, 99, False),
    ],
)
def test_rejects_invalid_order_block(ob: OrderBlockInput) -> None:
    candles = [{"open": 100, "high": 102, "low": 99, "close": 101}]
    with pytest.raises(ValueError):
        detect_breaker_and_mitigation_blocks(candles, [ob])


def test_rejects_non_finite_ohlc() -> None:
    candles = [{"open": 100, "high": float("inf"), "low": 99, "close": 101}]
    with pytest.raises(ValueError, match="finite"):
        detect_breaker_and_mitigation_blocks(
            candles, [OrderBlockInput(0, "BULLISH_OB", 99, 102, False)]
        )
