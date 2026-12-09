# Chart Vision Reference Review

This review separates reusable engineering patterns from claims that require our own validation. Public star counts are point-in-time signals, not quality guarantees.

## External references

| Project | Stars / signal observed | Useful approach | Adoption decision |
|---|---:|---|---|
| [ChartOCR / DeepRule](https://github.com/soap117/DeepRule) | About 151 stars in a public repository-tracking snapshot | Hybrid learned keypoint/component proposals plus deterministic post-processing; generic chart extraction | Adopt the hybrid architecture and intermediate representations. Do not assume generic plot extraction equals candle-level OHLC. |
| [ChartScanAI](https://github.com/Omar-Karimov/ChartScanAI) | 185 stars on its GitHub page when reviewed | YOLOv8 chart-pattern detection | Keep learned pattern classification downstream of verified market data; a pattern model cannot establish exact OHLC. |
| [chart-vision-mcp](https://github.com/nessos666/chart-vision-mcp) | Specialized local OpenCV/Tesseract project | HSV candle color masks, horizontal levels, zones, OCR, offline processing | Adopt local-first color/geometry analysis as candidate generation. Do not trust its visual levels as broker prices without calibration. |
| [chart-extractor](https://github.com/StephanAkkerman/chart-extractor) | Specialized OCR utility | RapidOCR-based symbol/title/price-pill extraction and structured parsing | Use as a metadata/OCR design reference. |
| [Chart Info Detector](https://github.com/StephanAkkerman/chart-info-detector) | Specialized YOLO detector with public dataset/model | Detect chart title and last-price-pill ROIs, then OCR | Potential future learned ROI fallback; no model dependency added yet. |
| [Vision Market Structure Analyzer](https://github.com/Rudra-kakade/vision-market-structure-analyzer) | Specialized CV pipeline | ROI-first preprocessing, pivots, support/resistance and trend-shift stages | Reinforces separate, reviewable stages; not adopted as a price source. |

## Implemented pipeline

1. chart_image_quality.py: image quality checks and preprocessing variants.
2. chart_region_detection.py: chart ROI proposals and padded crop coordinates.
3. chart_vision.py: OCR observations for symbol, timeframe, price, indicators and trade labels.
4. candle_geometry.py: colored plus Otsu-based monochrome candle silhouettes, including hollow-body candidates.
5. chart_matching.py: linear price-axis calibration, explicit video-time anchor mapping, and exact UTC MT5 OHLC matching.
6. chart_axis.py: independent x-axis time calibration and pixel geometry to OHLC candidate reconstruction.
7. chart_evidence.py: atomic JSON evidence manifest with source SHA-256, geometry, reconstruction, verification and provenance.

## Safety and quality rules

- Pixel y grows downward; price calibration must be grounded in at least two visible price labels.
- Time mapping must be grounded in at least two timezone-aware x-axis labels. The timeframe-floor timestamp is still a candidate.
- Open/close reconstruction requires an explicit chart color convention. Unknown and monochrome candle direction leaves open/close null.
- Geometry confidence is a heuristic, not a calibrated probability.
- Only exact UTC bar-open matches with all OHLC errors inside configured tolerance may be marked verified.
- No pattern model, OCR output, or pixel candidate is a trade signal or broker-grade truth by itself.
- Real screenshots from multiple brokers/themes, zoom levels, compressions and instruments remain mandatory before production claims.