# Chart Vision Reference Review

This note records external approaches reviewed for the chart-image pipeline. Repository star counts are approximate snapshots from public GitHub pages/search results and can change.

## References

| Project | Public signal | Relevant idea | What we adopt / do not adopt |
|---|---:|---|---|
| [ChartOCR / DeepRule](https://github.com/soap117/DeepRule) | About 151 stars reported in an October 2026 repository-tracking snapshot | Hybrid chart understanding: learned component/keypoint proposals plus deterministic post-processing; supports multiple chart families | Adopt the hybrid principle and explicit intermediate geometry. Do not treat generic plot extraction as validated candlestick OHLC extraction. |
| [ChartScanAI](https://github.com/Omar-Karimov/ChartScanAI) | 185 stars shown on its public GitHub page when reviewed | YOLOv8-based chart pattern recognition for stock/crypto chart images | Useful as a pattern-recognition reference, not as a source of broker-grade candle values. Pattern classification must remain downstream of data reconstruction. |
| [chart-extractor](https://github.com/StephanAkkerman/chart-extractor) | Small project; no meaningful star signal | TradingView-oriented title/price-pill detection, OCR, and parsing | Relevant for symbol/timeframe/last-price metadata and ROI design, not candle geometry. |
| [Chart Info Detector](https://github.com/StephanAkkerman/chart-info-detector) | Specialized public project | YOLO object detection for chart title and last-price-pill regions | Candidate reference for a future learned chart metadata detector if heuristic ROI quality proves insufficient. |

## Engineering decisions

1. Keep chart ROI detection, OCR, pixel geometry, axis calibration, and market-data verification as separate stages.
2. Use deterministic OpenCV geometry as a fast candidate generator; do not make it the final source of truth.
3. Preserve original-image pixel coordinates and candidate provenance so a reviewer can inspect every extraction.
4. Never promote pixel geometry to verified OHLC until price/time axes are calibrated and the resulting candle is compared with timestamp-aligned broker history.
5. Treat monochrome candles, overlays, chart themes, zoom, compression, and non-standard chart types as explicit validation gaps. The first implementation only proposes saturated colored candle silhouettes.

## Current implementation

- `chart_region_detection.py`: chart ROI proposals and crop coordinates.
- `chart_vision.py`: OCR observations for symbol, timeframe, price and trade labels.
- `candle_geometry.py`: colored candle pixel geometry proposals, retaining original-frame coordinates.
- `chart_matching.py`: exact UTC bar-open matching and OHLC tolerance checks against MT5 candles.

The new geometry detector is intentionally optional and conservative. It does not produce market prices or timestamps by itself.
