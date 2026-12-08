from fastapi.testclient import TestClient

from trading_intelligence.api.main import app


def test_market_structure_endpoint_exposes_displacement_and_inducement_parameters():
    candles = [
        {"timestamp": "2026-01-01T00:00:00Z", "open": 10, "high": 11, "low": 9, "close": 10},
        {"timestamp": "2026-01-01T00:01:00Z", "open": 10, "high": 11, "low": 9, "close": 10},
        {"timestamp": "2026-01-01T00:02:00Z", "open": 10, "high": 16, "low": 9, "close": 15.5},
    ]
    response = TestClient(app).post(
        "/api/v1/market-structure/analyze",
        json={
            "symbol": "XAUUSD",
            "timeframe": "M5",
            "candles": candles,
            "left_bars": 1,
            "right_bars": 1,
            "displacement_atr_period": 2,
            "displacement_atr_multiplier": 2.0,
            "displacement_min_body_ratio": 0.65,
            "displacement_close_location_threshold": 0.75,
            "inducement_max_bars": 12,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["parameters"]["displacement_atr_period"] == 2
    assert body["parameters"]["inducement_max_bars"] == 12
    assert body["summary"]["displacement_candle_count"] == 1
    assert body["displacement_candles"][0]["direction"] == "bullish"


def test_market_structure_endpoint_rejects_invalid_displacement_parameters():
    response = TestClient(app).post(
        "/api/v1/market-structure/analyze",
        json={
            "candles": [
                {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "open": 10,
                    "high": 11,
                    "low": 9,
                    "close": 10,
                },
                {
                    "timestamp": "2026-01-01T00:01:00Z",
                    "open": 10,
                    "high": 11,
                    "low": 9,
                    "close": 10,
                },
                {
                    "timestamp": "2026-01-01T00:02:00Z",
                    "open": 10,
                    "high": 11,
                    "low": 9,
                    "close": 10,
                },
            ],
            "left_bars": 1,
            "right_bars": 1,
            "displacement_atr_period": 0,
        },
    )

    assert response.status_code == 422
