import pytest

from trading_intelligence.market_structure import analyze_market_structure


def _candles():
    return [
        {
            "timestamp": f"2026-01-01T00:0{index}:00Z",
            "open": 8,
            "high": 10 + index,
            "low": 5 + index,
            "close": 8,
        }
        for index in range(3)
    ]


@pytest.mark.parametrize("invalid_candle", [None, "not-a-candle", 42])
def test_market_structure_rejects_non_object_candles(invalid_candle):
    candles = _candles()
    candles[1] = invalid_candle

    with pytest.raises(ValueError, match=r"candles\[1\] must be an object"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("left_bars", 1.5, "left_bars must be an integer"),
        ("right_bars", True, "right_bars must be an integer"),
        ("displacement_atr_period", 2.0, "displacement_atr_period must be an integer"),
        ("inducement_max_bars", False, "inducement_max_bars must be an integer"),
    ],
)
def test_market_structure_rejects_non_integer_window_parameters(parameter, value, message):
    kwargs = {"left_bars": 1, "right_bars": 1, parameter: value}
    with pytest.raises(ValueError, match=message):
        analyze_market_structure(_candles(), **kwargs)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("equal_tolerance_price", float("nan")),
        ("min_fvg_gap_price", float("inf")),
        ("liquidity_sweep_buffer_price", "0.1"),
        ("displacement_atr_multiplier", float("nan")),
        ("displacement_min_body_ratio", float("nan")),
        ("displacement_close_location_threshold", float("inf")),
    ],
)
def test_market_structure_rejects_non_finite_or_non_numeric_parameters(parameter, value):
    kwargs = {"left_bars": 1, "right_bars": 1, parameter: value}
    with pytest.raises(ValueError, match=f"{parameter} must be a finite number"):
        analyze_market_structure(_candles(), **kwargs)


def test_market_structure_rejects_boolean_ohlc_values():
    candles = _candles()
    candles[1]["close"] = True

    with pytest.raises(ValueError, match=r"candles\[1\]\.close must be numeric"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)


def test_market_structure_rejects_numeric_parameter_that_overflows_float_conversion():
    with pytest.raises(ValueError, match="displacement_atr_multiplier must be a finite number"):
        analyze_market_structure(
            _candles(),
            left_bars=1,
            right_bars=1,
            displacement_atr_multiplier=10**1000,
        )


def test_market_structure_rejects_ohlc_integer_that_overflows_float_conversion():
    candles = _candles()
    candles[1]["close"] = 10**1000

    with pytest.raises(ValueError, match=r"candles\\[1\\]\\.close must be numeric"):
        analyze_market_structure(candles, left_bars=1, right_bars=1)
