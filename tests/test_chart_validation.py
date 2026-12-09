from trading_intelligence.video.chart_validation import evaluate_chart_frame


def test_evaluate_chart_frame_scores_ticks_and_candle_price_errors() -> None:
    result = evaluate_chart_frame(
        {
            "frame": "xauusd_m15.png",
            "market": "XAUUSD",
            "timeframe": "M15",
            "axis_ticks": [
                {"price": 4300.0, "y_px": 100.0},
                {"price": 4200.0, "y_px": 200.0},
            ],
            "candles": [
                {"x_px": 250.0, "high_price": 4280.0, "low_price": 4260.0}
            ],
        },
        {
            "status": "calibrated_multi_tick_unverified",
            "ticks": [
                {"price": 4300.0, "y_px": 101.0},
                {"price": 4200.2, "y_px": 201.0},
                {"price": 4100.0, "y_px": 300.0},
            ],
            "price_candidates": [
                {
                    "candle_x_px": 252.0,
                    "high_price_candidate": 4281.5,
                    "low_price_candidate": 4259.0,
                },
                {
                    "candle_x_px": 400.0,
                    "high_price_candidate": 4200.0,
                    "low_price_candidate": 4190.0,
                },
            ],
        },
    )

    assert result["axis_tick_detection"]["true_positive"] == 2
    assert result["axis_tick_detection"]["false_positive"] == 1
    assert result["axis_tick_detection"]["recall"] == 1.0
    assert result["axis_tick_mean_absolute_price_error"] == 0.1
    assert result["candle_detection"]["true_positive"] == 1
    assert result["candle_detection"]["false_positive"] == 1
    assert result["candle_high_mean_absolute_error"] == 1.5
    assert result["candle_low_mean_absolute_error"] == 1.0


def test_evaluate_chart_frame_reports_zero_recall_when_detector_finds_nothing() -> None:
    result = evaluate_chart_frame(
        {"axis_ticks": [{"price": 4300.0, "y_px": 100.0}], "candles": []},
        {"status": "insufficient_axis_ticks", "ticks": [], "price_candidates": []},
    )

    assert result["axis_tick_detection"]["precision"] == 0.0
    assert result["axis_tick_detection"]["recall"] == 0.0
    assert result["candle_detection"]["f1"] == 0.0
