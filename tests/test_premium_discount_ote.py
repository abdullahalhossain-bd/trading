import pytest

from trading_intelligence.premium_discount_ote import (
    compute_dealing_range,
    evaluate_price_in_dealing_range,
    is_trade_aligned_with_premium_discount,
)


def test_bullish_range_calculates_ote_and_discount_buy():
    levels = compute_dealing_range(100, 200, "BULLISH")

    assert levels.equilibrium_50 == 150
    assert levels.ote_618 == 138.2
    assert levels.ote_705_sweet_spot == 129.5
    assert levels.ote_786 == 121.4
    assert levels.ote_zone == (121.4, 138.2)

    evaluation = evaluate_price_in_dealing_range(130, levels)
    assert evaluation.zone == "DISCOUNT"
    assert evaluation.in_ote is True
    assert evaluation.high_probability_buy is True
    assert evaluation.high_probability_sell is False


def test_bullish_premium_rejects_buy_and_is_not_sell_context():
    levels = compute_dealing_range(100, 200, "BULLISH")
    evaluation = evaluate_price_in_dealing_range(175, levels)

    assert evaluation.zone == "PREMIUM"
    assert evaluation.high_probability_buy is False
    assert evaluation.high_probability_sell is False


def test_bearish_range_calculates_ote_and_premium_sell():
    levels = compute_dealing_range(100, 200, "BEARISH")

    assert levels.ote_618 == 161.8
    assert levels.ote_705_sweet_spot == 170.5
    assert levels.ote_786 == 178.6
    assert levels.ote_zone == (161.8, 178.6)

    evaluation = evaluate_price_in_dealing_range(170, levels)
    assert evaluation.zone == "PREMIUM"
    assert evaluation.in_ote is True
    assert evaluation.high_probability_sell is True
    assert evaluation.high_probability_buy is False


def test_equilibrium_tolerance_and_out_of_range_classification():
    levels = compute_dealing_range(100, 200, "BULLISH")

    assert evaluate_price_in_dealing_range(150.5, levels).zone == "EQUILIBRIUM"
    assert evaluate_price_in_dealing_range(99, levels).zone == "OUT_OF_RANGE_BELOW"
    assert evaluate_price_in_dealing_range(201, levels).zone == "OUT_OF_RANGE_ABOVE"


def test_trade_alignment_can_require_ote():
    aligned, evaluation = is_trade_aligned_with_premium_discount(
        130, 100, 200, "BULLISH", "BUY", require_ote=True
    )
    assert aligned is True
    assert evaluation.in_ote is True

    aligned, _ = is_trade_aligned_with_premium_discount(
        145, 100, 200, "BULLISH", "BUY", require_ote=True
    )
    assert aligned is False


@pytest.mark.parametrize(
    ("low", "high", "trend"),
    [
        (200, 100, "BULLISH"),
        (100, 100, "BULLISH"),
        (100, 200, "SIDEWAYS"),
        (float("nan"), 200, "BULLISH"),
        (100, float("inf"), "BEARISH"),
    ],
)
def test_rejects_invalid_dealing_ranges(low, high, trend):
    with pytest.raises(ValueError):
        compute_dealing_range(low, high, trend)


@pytest.mark.parametrize("price", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_current_price(price):
    levels = compute_dealing_range(100, 200, "BULLISH")
    with pytest.raises(ValueError, match="current_price"):
        evaluate_price_in_dealing_range(price, levels)


def test_rejects_invalid_tolerance_and_action():
    levels = compute_dealing_range(100, 200, "BULLISH")
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_price_in_dealing_range(130, levels, eq_tolerance_pct=-0.1)
    with pytest.raises(ValueError, match="action"):
        is_trade_aligned_with_premium_discount(
            130, 100, 200, "BULLISH", "HOLD"
        )
