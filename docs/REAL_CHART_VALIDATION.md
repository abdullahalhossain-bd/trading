# Real Chart Validation Dataset

This benchmark is the required next gate before using chart-derived prices in strategy research. It evaluates detector output against manually labelled screenshots; it does not certify market data or authorize trading.

## Dataset requirements

Collect screenshots from actual chart platforms, not generated/synthetic images. Start with both XAUUSD and BTCUSD and include multiple timeframes, zoom levels, themes, and chart layouts. Keep original image files unchanged. Store them outside Git if they contain account IDs, balances, broker details, private watchlists, or other sensitive information.

For every frame, manually annotate:
- Market symbol and timeframe visible in the screenshot.
- At least three visible price-axis ticks where possible, with the numeric price and pixel-center y-coordinate.
- Candle centers (x-coordinate) and expected high/low prices for a representative set of clearly visible candles.
- Chart platform/theme and whether the axis is linear. Do not include logarithmic or broken axes in the initial acceptance set.

Use the following JSON manifest shape:

```json
{
  "frames": [
    {
      "frame": "xauusd_m15_001.png",
      "market": "XAUUSD",
      "timeframe": "M15",
      "axis_ticks": [
        {"price": 4300.0, "y_px": 112.0},
        {"price": 4295.0, "y_px": 168.0},
        {"price": 4290.0, "y_px": 224.0}
      ],
      "candles": [
        {"x_px": 310.0, "high_price": 4298.4, "low_price": 4293.1}
      ]
    }
  ]
}
```

Pixel coordinates must refer to the original, unscaled image. Prices must be read from the visible chart scale or a trusted matching platform data export. Never infer labels from the detector output itself.

## Evaluation

Use `evaluate_chart_frame` to compare OCR tick candidates and mapped candle high/low candidates with the annotations. The report includes:
- Tick precision, recall, F1, and mean absolute price error.
- Candle candidate precision, recall, F1, and high/low mean absolute error.
- Detector status for every frame.

The evaluator matches axis ticks by y-coordinate and then checks price tolerance. Candle candidates are matched by x-coordinate before price errors are calculated. Review thresholds before interpreting the scores; do not compare results across different price scales without normalizing errors.

## Initial acceptance gate

Do not promote image-derived OHLC to verified data. Before considering the detector useful for research:
1. Include at least 30 real frames per market across at least three timeframes.
2. Include both light and dark themes and at least two zoom levels.
3. Report per-market and per-timeframe precision/recall, not only a combined average.
4. Manually inspect all false positives and a sample of false negatives.
5. Keep open/close unknown until candle semantics are independently validated.
6. Keep all output labelled unverified and fail closed when tick consensus is absent.

The repository currently has no labelled real-chart screenshot dataset. Accuracy scores must remain unreported until the dataset is supplied and evaluated.
