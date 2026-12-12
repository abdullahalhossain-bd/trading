import pytest

from trading_intelligence.market_structure import (
    _detect_inducement_sequences,
    _detect_structure_breaks,
    analyze_market_structure,
)


def _candles(highs, lows):
    return [
        {
            "timestamp": f"2026-01-01T00:{index:02d}:00Z",
            "open": (high + low) / 2,
            "high": high,
            "low": low,
            "close": (high + low) / 2,
        }
        for index, (high, low) in enumerate(zip(highs, lows, strict=True))
    ]


def test_confirmed_fractal_pivots_have_later_confirmation_timestamp():
    candles = _candles(
        [10, 12, 11, 13, 12, 14, 13, 12, 11],
        [5, 6, 4, 7, 5, 8, 6, 7, 8],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    highs = [pivot for pivot in result["pivots"] if pivot["pivot_type"] == "high"]
    lows = [pivot for pivot in result["pivots"] if pivot["pivot_type"] == "low"]

    assert [pivot["label"] for pivot in highs] == ["initial_high", "HH", "HH"]
    assert [pivot["label"] for pivot in lows] == ["initial_low", "HL", "HL"]
    assert highs[0]["pivot_index"] == 1
    assert highs[0]["confirmed_at_index"] == 2
    assert highs[0]["confirmation_timestamp"] == candles[2]["timestamp"]
    assert result["summary"]["structure_bias"] == "bullish_structure"


def test_market_structure_classifies_lower_high_and_lower_low():
    candles = _candles(
        [10, 14, 12, 13, 11, 12, 10, 11, 9],
        [5, 7, 4, 6, 3, 5, 2, 4, 1],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    highs = [pivot["label"] for pivot in result["pivots"] if pivot["pivot_type"] == "high"]
    lows = [pivot["label"] for pivot in result["pivots"] if pivot["pivot_type"] == "low"]

    assert "LH" in highs
    assert "LL" in lows
    assert result["summary"]["structure_bias"] == "bearish_structure"


def test_equal_high_and_low_use_explicit_price_tolerance():
    candles = _candles(
        [10, 12, 11, 12.05, 11, 13, 12],
        [5, 6, 4, 5, 4.05, 6, 5],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1, equal_tolerance_price=0.1)
    labels = {pivot["label"] for pivot in result["pivots"]}
    assert "EH" in labels
    assert "EL" in labels


def test_market_structure_rejects_unsorted_timestamps():
    candles = _candles([10, 12, 11], [5, 6, 4])
    candles[2]["timestamp"] = candles[0]["timestamp"]
    with pytest.raises(ValueError, match="strictly increasing"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)


def test_market_structure_rejects_invalid_ohlc():
    candles = _candles([10, 12, 11], [5, 6, 4])
    candles[1]["high"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)


def test_market_structure_rejects_insufficient_history():
    with pytest.raises(ValueError, match="Not enough candles"):
        analyze_market_structure(_candles([10, 12], [5, 6]), left_bars=1, right_bars=1)


def test_bos_and_choch_only_trigger_after_pivot_confirmation():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 12, "high": 14, "low": 8, "close": 13},
        {"timestamp": "2026-01-01T00:04:00Z", "open": 6, "high": 13, "low": 4, "close": 4.5},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)

    assert [(event["event_type"], event["direction"]) for event in result["structure_breaks"]] == [
        ("BOS", "bullish"),
        ("CHoCH", "bearish"),
    ]
    first, second = result["structure_breaks"]
    assert first["break_index"] == 3
    assert first["pivot_confirmation_index"] == 2
    assert first["bars_after_pivot_confirmation"] == 1
    assert first["break_basis"] == "candle_close"
    assert second["break_index"] == 4
    assert second["broken_level"] == 5


def test_structure_breaks_do_not_reuse_a_broken_pivot():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 12, "high": 14, "low": 8, "close": 13},
        {"timestamp": "2026-01-01T00:04:00Z", "open": 12, "high": 13, "low": 9, "close": 12},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    bullish_events = [
        event for event in result["structure_breaks"] if event["direction"] == "bullish"
    ]
    assert len(bullish_events) == 1


def test_wick_sweep_without_close_break_does_not_emit_bos_or_choch():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 8, "high": 14, "low": 3, "close": 8},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    assert result["structure_breaks"] == []

    wick_result = analyze_market_structure(candles, left_bars=1, right_bars=1, break_basis="wick")
    assert len(wick_result["structure_breaks"]) == 1
    assert wick_result["structure_breaks"][0]["break_basis"] == "wick"
    assert wick_result["structure_breaks"][0]["status"] == "wick_basis_triggered"


def test_learned_bos_basis_does_not_change_choch_confirmation_basis():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 9, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 8, "high": 11, "low": 6, "close": 9},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 10, "low": 4, "close": 6},
    ]
    pivots = [
        {
            "pivot_type": "high",
            "pivot_index": 0,
            "confirmed_at_index": 0,
            "price": 10,
            "pivot_timestamp": candles[0]["timestamp"],
            "confirmation_timestamp": candles[0]["timestamp"],
        },
        {
            "pivot_type": "low",
            "pivot_index": 0,
            "confirmed_at_index": 0,
            "price": 5,
            "pivot_timestamp": candles[0]["timestamp"],
            "confirmation_timestamp": candles[0]["timestamp"],
        },
    ]

    learned_bos_only = _detect_structure_breaks(
        candles,
        pivots,
        break_basis="candle_close",
        bos_break_basis="wick",
        choch_break_basis="candle_close",
    )
    assert [item["event_type"] for item in learned_bos_only] == ["BOS"]
    assert learned_bos_only[0]["break_basis"] == "wick"

    wick_for_both = _detect_structure_breaks(
        candles,
        pivots,
        break_basis="candle_close",
        bos_break_basis="wick",
        choch_break_basis="wick",
    )
    assert [item["event_type"] for item in wick_for_both] == ["BOS", "CHoCH"]


def test_fair_value_gap_detection_and_mitigation_status():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 9, "high": 10, "low": 8, "close": 9},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 9, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 12, "high": 13, "low": 11, "close": 12},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 11, "high": 12, "low": 10.5, "close": 11},
        {"timestamp": "2026-01-01T00:04:00Z", "open": 10.5, "high": 11, "low": 9, "close": 9.5},
        {"timestamp": "2026-01-01T00:05:00Z", "open": 8, "high": 9, "low": 7, "close": 8},
        {"timestamp": "2026-01-01T00:06:00Z", "open": 7, "high": 8, "low": 6, "close": 7},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1)
    bullish = [gap for gap in result["fair_value_gaps"] if gap["direction"] == "bullish"]
    bearish = [gap for gap in result["fair_value_gaps"] if gap["direction"] == "bearish"]

    assert bullish[0]["lower_bound"] == 10
    assert bullish[0]["upper_bound"] == 11
    assert bullish[0]["status_as_of_last_candle"] == "fully_mitigated"
    assert bullish[0]["first_touch_index"] == 3
    assert bullish[0]["mitigation_index"] == 4
    assert bearish
    assert result["summary"]["fair_value_gap_count"] == len(result["fair_value_gaps"])


def test_fair_value_gap_minimum_size_filter_and_no_future_mitigation():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 9, "high": 10, "low": 8, "close": 9},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 9, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 12, "high": 13, "low": 11, "close": 12},
    ]
    result = analyze_market_structure(candles, left_bars=1, right_bars=1, min_fvg_gap_price=1.1)
    assert result["fair_value_gaps"] == []

    unfiltered = analyze_market_structure(candles, left_bars=1, right_bars=1)
    assert unfiltered["fair_value_gaps"][0]["status_as_of_last_candle"] == "unmitigated"
    assert unfiltered["fair_value_gaps"][0]["mitigation_timestamp"] is None


def test_fair_value_gap_rejects_invalid_minimum_size():
    candles = _candles([10, 12, 11], [5, 6, 4])
    with pytest.raises(ValueError, match="min_fvg_gap_price"):
        analyze_market_structure(candles, left_bars=1, right_bars=1, min_fvg_gap_price=-1)


def _bullish_break_candles(retest=None):
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 12, "low": 7, "close": 11},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 9, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 11, "high": 14, "low": 8, "close": 13},
    ]
    if retest is not None:
        candles.append(
            {
                "timestamp": "2026-01-01T00:04:00Z",
                "open": retest[0],
                "high": retest[1],
                "low": retest[2],
                "close": retest[3],
            }
        )
    return candles


def test_bullish_order_block_uses_last_bearish_candle_before_confirmed_break():
    result = analyze_market_structure(
        _bullish_break_candles((11, 12, 9, 10)), left_bars=1, right_bars=1
    )
    blocks = [block for block in result["order_blocks"] if block["direction"] == "bullish"]

    assert len(blocks) == 1
    assert blocks[0]["origin_index"] == 2
    assert blocks[0]["lower_bound"] == 5
    assert blocks[0]["upper_bound"] == 11
    assert blocks[0]["break_index"] == 3
    assert blocks[0]["first_touch_index"] == 4
    assert blocks[0]["status_as_of_last_candle"] == "partially_mitigated"
    assert result["summary"]["order_block_count"] == len(result["order_blocks"])


def test_order_block_distinguishes_full_mitigation_from_invalidation():
    fully_mitigated = analyze_market_structure(
        _bullish_break_candles((6, 8, 4, 6)), left_bars=1, right_bars=1
    )
    invalidated = analyze_market_structure(
        _bullish_break_candles((5, 8, 4, 4.5)), left_bars=1, right_bars=1
    )

    assert fully_mitigated["order_blocks"][0]["status_as_of_last_candle"] == "fully_mitigated"
    assert invalidated["order_blocks"][0]["status_as_of_last_candle"] == "invalidated"
    assert invalidated["order_blocks"][0]["invalidation_index"] == 4


def test_equal_highs_form_buy_side_pool_and_later_rejection_is_a_sweep():
    candles = _candles(
        [10, 12, 11, 12, 11, 13, 10],
        [8, 7, 8, 7, 8, 7, 8],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1, equal_tolerance_price=0.0)
    pools = result["liquidity_pools"]
    buy_pool = next(pool for pool in pools if pool["liquidity_side"] == "buy_side")

    assert buy_pool["level"] == 12
    assert buy_pool["pivot_indices"] == [1, 3]
    assert buy_pool["confirmation_index"] == 4
    assert buy_pool["status_as_of_last_candle"] == "swept"
    assert buy_pool["first_sweep_index"] == 5
    assert result["liquidity_sweeps"][0]["status"] == "wick_through_rejection_close"
    assert result["liquidity_sweeps"][0]["sweep_index"] == 5


def test_equal_lows_form_sell_side_pool_and_later_rejection_is_a_sweep():
    candles = _candles(
        [14, 15, 14, 15, 14, 13, 14],
        [8, 6, 7, 6, 7, 5, 8],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1, equal_tolerance_price=0.0)
    sell_pool = next(
        pool for pool in result["liquidity_pools"] if pool["liquidity_side"] == "sell_side"
    )

    assert sell_pool["level"] == 6
    assert sell_pool["pivot_indices"] == [1, 3]
    assert sell_pool["confirmation_index"] == 4
    assert sell_pool["status_as_of_last_candle"] == "swept"
    assert sell_pool["first_sweep_index"] == 5
    assert result["liquidity_sweeps"][0]["liquidity_side"] == "sell_side"


def test_liquidity_pool_cannot_be_swept_before_all_equal_pivots_confirm():
    candles = _candles(
        [10, 12, 11, 12.05, 12.03],
        [8, 7, 8, 7, 8],
    )
    result = analyze_market_structure(candles, left_bars=1, right_bars=1, equal_tolerance_price=0.1)
    buy_pool = next(
        pool for pool in result["liquidity_pools"] if pool["liquidity_side"] == "buy_side"
    )

    assert buy_pool["confirmation_index"] == 4
    assert buy_pool["status_as_of_last_candle"] == "unswept"
    assert result["liquidity_sweeps"] == []


def test_liquidity_sweep_buffer_filters_small_wick_penetrations():
    candles = _candles(
        [10, 12, 11, 12, 11, 12.2, 10],
        [8, 7, 8, 7, 8, 7, 8],
    )
    result = analyze_market_structure(
        candles,
        left_bars=1,
        right_bars=1,
        equal_tolerance_price=0.0,
        liquidity_sweep_buffer_price=0.5,
    )

    assert result["liquidity_sweeps"] == []
    assert all(pool["status_as_of_last_candle"] == "unswept" for pool in result["liquidity_pools"])


def test_liquidity_sweep_buffer_rejects_negative_values():
    with pytest.raises(ValueError, match="liquidity_sweep_buffer_price"):
        analyze_market_structure(
            _candles([10, 12, 11], [5, 6, 4]),
            left_bars=1,
            right_bars=1,
            liquidity_sweep_buffer_price=-0.1,
        )


def test_displacement_requires_large_body_and_close_near_directional_extreme():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 10, "high": 11, "low": 9, "close": 10},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 11, "low": 9, "close": 10},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 10, "high": 16, "low": 9, "close": 15.5},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 15, "high": 16, "low": 14, "close": 14.5},
    ]
    result = analyze_market_structure(
        candles,
        left_bars=1,
        right_bars=1,
        displacement_atr_period=2,
        displacement_atr_multiplier=2.0,
        displacement_min_body_ratio=0.65,
        displacement_close_location_threshold=0.75,
    )

    assert len(result["displacement_candles"]) == 1
    event = result["displacement_candles"][0]
    assert event["index"] == 2
    assert event["direction"] == "bullish"
    assert event["range_atr_multiple"] >= 2.0
    assert event["body_ratio"] >= 0.65


def test_displacement_rejects_small_body_and_weak_close_location():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 10, "high": 11, "low": 9, "close": 10},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 11, "low": 9, "close": 10},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 10, "high": 16, "low": 9, "close": 12},
    ]
    result = analyze_market_structure(
        candles,
        left_bars=1,
        right_bars=1,
        displacement_atr_period=2,
        displacement_atr_multiplier=2.0,
    )

    assert result["displacement_candles"] == []


def test_inducement_candidate_links_sweep_displacement_and_later_structure_break():
    sweeps = [
        {
            "liquidity_side": "buy_side",
            "pool_id": "buy_side_1",
            "sweep_index": 5,
            "sweep_timestamp": "2026-01-01T00:05:00Z",
        }
    ]
    displacement = [
        {
            "direction": "bearish",
            "index": 7,
            "timestamp": "2026-01-01T00:07:00Z",
        }
    ]
    breaks = [
        {
            "direction": "bearish",
            "event_type": "CHoCH",
            "break_index": 8,
            "break_timestamp": "2026-01-01T00:08:00Z",
        }
    ]

    result = _detect_inducement_sequences(sweeps, breaks, displacement, max_bars=10)

    assert len(result) == 1
    assert result[0]["inducement_side"] == "buy_side"
    assert result[0]["direction"] == "bearish"
    assert result[0]["displacement_index"] == 7
    assert result[0]["structure_break_index"] == 8
    assert result[0]["status"] == "candidate_sequence"


def test_inducement_requires_displacement_between_sweep_and_structure_break():
    sweeps = [
        {
            "liquidity_side": "sell_side",
            "pool_id": "sell_side_1",
            "sweep_index": 5,
            "sweep_timestamp": "2026-01-01T00:05:00Z",
        }
    ]
    displacement = [
        {
            "direction": "bullish",
            "index": 4,
            "timestamp": "2026-01-01T00:04:00Z",
        }
    ]
    breaks = [
        {
            "direction": "bullish",
            "event_type": "BOS",
            "break_index": 7,
            "break_timestamp": "2026-01-01T00:07:00Z",
        }
    ]

    assert _detect_inducement_sequences(sweeps, breaks, displacement, max_bars=10) == []


def test_displacement_and_inducement_parameters_are_validated():
    candles = _candles([10, 12, 11], [5, 6, 4])
    with pytest.raises(ValueError, match="displacement_atr_period"):
        analyze_market_structure(candles, left_bars=1, right_bars=1, displacement_atr_period=0)
    with pytest.raises(ValueError, match="inducement_max_bars"):
        analyze_market_structure(candles, left_bars=1, right_bars=1, inducement_max_bars=0)


def test_market_structure_accepts_mixed_naive_and_aware_timestamps():
    candles = _candles([10, 12, 11], [5, 6, 4])
    candles[0]["timestamp"] = "2026-01-01T00:00:00"
    candles[1]["timestamp"] = "2026-01-01T06:01:00+06:00"
    candles[2]["timestamp"] = "2026-01-01T00:02:00Z"

    result = analyze_market_structure(candles, left_bars=1, right_bars=1)

    assert result["candle_count"] == 3


def test_market_structure_compares_timestamps_by_utc_instant():
    candles = _candles([10, 12, 11], [5, 6, 4])
    candles[0]["timestamp"] = "2026-01-01T00:00:00Z"
    candles[1]["timestamp"] = "2026-01-01T06:00:00+06:00"
    candles[2]["timestamp"] = "2026-01-01T00:02:00Z"

    with pytest.raises(ValueError, match="strictly increasing"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)


def test_same_candle_high_and_low_pivots_are_consumed_independently():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 8, "high": 10, "low": 6, "close": 8},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 8, "high": 12, "low": 4, "close": 10},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 8, "high": 11, "low": 5, "close": 8},
        {"timestamp": "2026-01-01T00:03:00Z", "open": 12, "high": 14, "low": 7, "close": 13},
        {"timestamp": "2026-01-01T00:04:00Z", "open": 6, "high": 13, "low": 1, "close": 2},
    ]

    result = analyze_market_structure(candles, left_bars=1, right_bars=1)

    same_candle_pivots = [pivot for pivot in result["pivots"] if pivot["pivot_index"] == 1]
    assert {pivot["pivot_type"] for pivot in same_candle_pivots} == {"high", "low"}
    assert [
        (event["event_type"], event["direction"], event["pivot_index"])
        for event in result["structure_breaks"]
    ] == [
        ("BOS", "bullish", 1),
        ("CHoCH", "bearish", 1),
    ]
