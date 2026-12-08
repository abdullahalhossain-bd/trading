# Chart Price-Axis Calibration

## Endpoint

After extracting video frames, call:

`POST /api/v1/videos/{video_id}/calibrate-chart-price-axis/{frame_index}`

The endpoint runs local Tesseract OCR and OpenCV chart-structure analysis on the selected frame. It searches for high-confidence numeric OCR words in a narrow band near the right side of the detected chart region, then fits a robust linear mapping from image y-pixels to price.

## Calibration rules

- Requires a detected chart-region candidate and at least two distinct, consistently ordered axis ticks.
- Prefers three or more agreeing ticks and rejects OCR outliers using a pair-consensus fit.
- Assumes a standard linear chart axis where price decreases as image y increases.
- Rejects missing, ambiguous, duplicate, or inconsistent tick observations rather than inventing a scale.
- The fit and all mapped prices remain explicitly unverified.

When a mapping is available, the response includes candidate prices for candle upper/lower wick endpoints and body top/bottom edges. It deliberately does not infer open/close because candle color conventions and body direction have not been independently established.

## Important limitations

- Logarithmic, broken, and non-linear chart axes are unsupported.
- OCR may misread digits or decimal separators; two ticks alone cannot validate the scale.
- The chart-region and candle geometry detectors are heuristic and may include overlays or miss hollow/thin candles.
- A mapped pixel candidate is not broker market data and is not verified OHLC.
- Real XAUUSD and BTCUSD chart-frame validation is still required before using these candidates in reconstruction or strategy evaluation.

The event is persisted as `chart_price_axis_calibration` and can be inspected through the video events/timeline APIs.
