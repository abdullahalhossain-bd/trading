# Broker-calibrated sampled-frame benchmark

The video worker already extracts a bounded frame set into data/videos/processed/video_<ID>/frames. The benchmark consumes those sampled frames as an opt-in validation pass.

## Calibration JSON

Create a profile for each broker, symbol, chart layout, zoom and timeframe. Anchors must be measured from visible axis labels on the same chart.

    {
      "calibration_id": "broker-eurusd-m5-layout-a",
      "broker": "Broker display name",
      "symbol": "EURUSD",
      "timeframe_seconds": 300,
      "roi": {"x": 180, "y": 35, "width": 1100, "height": 620},
      "price_axis_anchors": [
        {"pixel_y": 80, "price": 1.10500},
        {"pixel_y": 580, "price": 1.10000}
      ],
      "time_axis_anchors": [
        {"pixel_x": 220, "market_time": "2026-12-09T08:00:00Z"},
        {"pixel_x": 1020, "market_time": "2026-12-09T13:00:00Z"}
      ],
      "color_direction_map": {
        "bullish_color_candidate": "bullish",
        "bearish_color_candidate": "bearish"
      },
      "price_tolerance": 0.00002
    }

Replace all example values with measured values. Market-time anchors require an explicit timezone. Price tolerance uses broker-native price units.

## Broker history CSV

Export exact bar-open timestamps with these columns:

    timestamp,symbol,open,high,low,close
    2026-12-09T08:00:00Z,EURUSD,1.10200,1.10300,1.10100,1.10250

Do not mix feeds, symbols, timeframes, adjusted prices or server timezones.

## Run on sampled video frames

Install video extras and run from repository root:

    pip install -e ".[video,ocr]"
    python scripts/benchmark_chart_frames.py --frame-dir "data/videos/processed/video_3/frames" --calibration "configs/chart_calibration/eurusd_m5_broker.json" --broker-csv "data/market_history/eurusd_m5.csv" --every-n 5 --limit 200 --output "data/benchmarks/video_3_eurusd_m5.json"

The report includes per-frame ROI/candidate/verification status and aggregate verified-frame and match-ratio metrics. Verification requires exact UTC bar-open matches and all OHLC fields within tolerance.

## Integration boundary

The upload worker currently extracts frames and persists chart OCR observations. This benchmark can run over that exact extracted frame directory, but it is not yet automatically invoked by upload processing or exposed through a dedicated HTTP endpoint. That integration should follow only after a reviewed broker profile is persisted per video; OCR must never invent calibration anchors.

## Broker-profile acceptance checklist

- Recalibrate for each broker, symbol, timeframe, zoom, theme and display layout.
- Use multiple price/time anchors across the plot to detect bad labels or nonlinear axes.
- Validate on a labelled holdout set, not the bars used to tune calibration.
- Report candidate coverage, exact timestamp match ratio, OHLC MAE, maximum absolute error and false verification rate.
- Test daylight-saving transitions and broker server-time offsets against known bars.
- Never use pixel-derived OHLC for live orders or strategy learning without separate human approval and evidence review.


## API: analyze one sampled frame

After frame extraction, the calibrated API endpoint can run the same chart
pipeline and persist a VideoEvent plus a source-hashed evidence manifest:

    POST /api/v1/videos/{video_id}/analyze-chart-frame/{frame_index}/calibrated

The JSON body accepts the same calibration keys plus an optional broker_candles
array (each candle must include an exact timezone-aware timestamp and OHLC).
For large broker histories, prefer the offline benchmark CLI rather than
sending thousands of candles in an API request. Example:

    {
      "broker": "Broker display name",
      "symbol": "EURUSD",
      "calibration_id": "eurusd-m5-layout-a",
      "timeframe_seconds": 300,
      "roi": {"x": 180, "y": 35, "width": 1100, "height": 620},
      "price_axis_anchors": [
        {"pixel_y": 80, "price": 1.105},
        {"pixel_y": 580, "price": 1.100}
      ],
      "time_axis_anchors": [
        {"pixel_x": 220, "market_time": "2026-12-09T08:00:00Z"},
        {"pixel_x": 1020, "market_time": "2026-12-09T13:00:00Z"}
      ],
      "color_direction_map": {"green": "bullish", "red": "bearish"},
      "price_tolerance": 0.00002,
      "broker_candles": []
    }

The endpoint is deliberately opt-in; the automatic upload worker cannot
manufacture broker/time-axis calibration. Calibrated chart events are included
in the observation ledger on the next ledger build. The extraction pipeline
continues to mark video output as review-required.
