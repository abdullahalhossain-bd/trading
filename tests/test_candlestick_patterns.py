import pytest
from fastapi.testclient import TestClient

from trading_intelligence.api.main import app
from trading_intelligence.candlestick_patterns import detect_candlestick_patterns


def _candle(index, open_price, high, low, close):
    return {
        "timestamp": f"2026-01-01T00:{index:02d}:00Z",
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
    }


def test_detects_bullish_and_bearish_engulfing():
    candles = [
        _candle(0, 10, 11, 8, 9),
        _candle(1, 8, 12, 7, 11),
        _candle(2, 10, 12, 9, 11),
        _candle(3, 12, 13, 8, 9),
    ]
    result = detect_candlestick_patterns(candles)
    found = {(item["pattern"], item["index"]) for item in result["patterns"]}

    assert ("bullish_engulfing", 1) in found
    assert ("bearish_engulfing", 3) in found
    assert result["source_preserved"] is True
    assert result["lookahead_used"] is False


def test_detects_doji_marubozu_and_spinning_top():
    candles = [
        _candle(0, 10, 12, 8, 10.1),
        _candle(1, 10, 14, 10, 13.8),
        _candle(2, 10, 13, 7, 11),
    ]
    found = {item["pattern"] for item in detect_candlestick_patterns(candles)["patterns"]}

    assert "doji" in found
    assert "bullish_marubozu" in found
    assert "spinning_top" in found


def test_detects_inside_and_outside_bars():
    candles = [
        _candle(0, 10, 12, 8, 11),
        _candle(1, 10, 11, 9, 10.5),
        _candle(2, 10, 13, 7, 12),
    ]
    found = {
        (item["pattern"], item["index"])
        for item in detect_candlestick_patterns(candles)["patterns"]
    }

    assert ("inside_bar", 1) in found
    assert ("outside_bar", 2) in found


def test_pattern_detector_rejects_invalid_ohlc_and_timestamps():
    with pytest.raises(ValueError, match="high is inconsistent"):
        detect_candlestick_patterns([_candle(0, 10, 9, 8, 10)])
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_candlestick_patterns([_candle(0, 10, 11, 9, 10), _candle(0, 10, 11, 9, 10)])


def test_pattern_detector_rejects_non_finite_values():
    candles = [_candle(0, 10, float("nan"), 9, 10)]
    with pytest.raises(ValueError, match="must be finite"):
        detect_candlestick_patterns(candles)


def test_candlestick_pattern_api_returns_candidates_without_trade_signals():
    response = TestClient(app).post(
        "/api/v1/candlestick-patterns/analyze",
        json={
            "symbol": "XAUUSD",
            "timeframe": "M5",
            "candles": [
                _candle(0, 10, 11, 8, 9),
                _candle(1, 8, 12, 7, 11),
            ],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["symbol"] == "XAUUSD"
    assert body["detector"] == "ohlc_rule_based_candlesticks_v1"
    assert any(item["pattern"] == "bullish_engulfing" for item in body["patterns"])
    assert body["patterns"][0]["interpretation_status"] == "ohlc_derived_unverified"


def test_candlestick_pattern_api_rejects_empty_candles():
    response = TestClient(app).post(
        "/api/v1/candlestick-patterns/analyze",
        json={"candles": []},
    )

    assert response.status_code == 422
