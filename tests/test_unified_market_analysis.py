import json

from fastapi.testclient import TestClient

from trading_intelligence.api.main import app
from trading_intelligence.unified_market_analysis import analyze_unified_market


def _candle(index, open_price, high, low, close):
    return {
        "timestamp": f"2026-01-01T00:{index:02d}:00Z",
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
    }


def _history():
    return [
        _candle(0, 10, 11, 7, 8),
        _candle(1, 7, 13, 6, 12),
        _candle(2, 9, 11, 5, 8),
        _candle(3, 11, 15, 8, 14),
        _candle(4, 12, 14, 9, 12.5),
        _candle(5, 8, 12, 7, 11),
    ]


def test_unified_analysis_combines_structure_and_candlestick_evidence():
    candles = _history()
    result = analyze_unified_market(
        candles, symbol="XAUUSD", timeframe="M5", left_bars=1, right_bars=1
    )

    assert result["detector"] == "unified_ohlc_evidence_v1"
    assert result["source_preserved"] is True
    assert result["lookahead_used"] is False
    assert result["status"] == "analysis_only_no_trade_signal"
    assert result["symbol"] == "XAUUSD"
    assert result["timeframe"] == "M5"
    assert result["market_structure"]["structure_breaks"]
    assert result["candlestick_patterns"]["patterns"]
    assert result["summary"]["structure_break_count"] == len(
        result["market_structure"]["structure_breaks"]
    )
    assert result["summary"]["candlestick_pattern_count"] == len(
        result["candlestick_patterns"]["patterns"]
    )


def test_timeline_places_pivots_at_confirmation_not_extreme_time():
    result = analyze_unified_market(_history(), left_bars=1, right_bars=1)
    pivot = result["market_structure"]["pivots"][0]
    event = next(
        item
        for item in result["evidence_timeline"]
        if item["event_type"] == "confirmed_swing_pivot"
        and item["details"]["pivot_index"] == pivot["pivot_index"]
    )

    assert event["index"] == pivot["confirmed_at_index"]
    assert event["timestamp"] == pivot["confirmation_timestamp"]
    assert event["timestamp"] != pivot["pivot_timestamp"]


def test_timeline_is_sorted_and_uses_only_supplied_candle_indices():
    candles = _history()
    result = analyze_unified_market(candles, left_bars=1, right_bars=1)
    indices = [event["index"] for event in result["evidence_timeline"]]

    assert indices == sorted(indices)
    assert all(0 <= index < len(candles) for index in indices)
    assert result["as_of_timestamp"] == candles[-1]["timestamp"]


def test_unified_market_analysis_api_returns_analysis_only_payload():
    response = TestClient(app).post(
        "/api/v1/market-analysis/analyze",
        json={
            "symbol": "XAUUSD",
            "timeframe": "M5",
            "left_bars": 1,
            "right_bars": 1,
            "candles": _history(),
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "analysis_only_no_trade_signal"
    assert body["summary"]["candle_count"] == len(_history())
    assert "evidence_timeline" in body
    assert "market_structure" in body
    assert "candlestick_patterns" in body


def test_unified_market_analysis_api_rejects_insufficient_candles():
    response = TestClient(app).post(
        "/api/v1/market-analysis/analyze",
        json={"candles": _history()[:3]},
    )

    assert response.status_code == 422


def test_unified_market_analysis_api_rejects_non_finite_candle_prices():
    candles = _history()
    candles[2]["close"] = float("nan")
    response = TestClient(app).post(
        "/api/v1/market-analysis/analyze",
        content=json.dumps({"candles": candles}),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422


def test_unified_market_analysis_api_rejects_non_finite_detector_parameters():
    response = TestClient(app).post(
        "/api/v1/market-analysis/analyze",
        content=json.dumps(
            {"candles": _history(), "displacement_atr_multiplier": float("inf")}
        ),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422


def test_unified_market_analysis_api_rejects_inconsistent_ohlc():
    candles = _history()
    candles[2]["high"] = 4
    response = TestClient(app).post(
        "/api/v1/market-analysis/analyze",
        json={"candles": candles},
    )

    assert response.status_code == 422
