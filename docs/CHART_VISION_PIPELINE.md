# Chart Vision Pipeline Usage

Install optional image dependencies:

```powershell
pip install -e ".[video,ocr,dev]"
```

Tesseract must also be installed as an operating-system executable for OCR. OCR is best-effort and can be absent; geometry and evidence persistence do not require it.

## Review-first extraction

```python
from trading_intelligence.video.chart_pipeline import analyze_chart_image

result = analyze_chart_image(
    "chart-frame.png",
    roi={"x": 120, "y": 80, "width": 1100, "height": 620},
    evidence_path="artifacts/chart-evidence.json",
    provenance={
        "video_id": "video-123",
        "frame_index": 42,
        "video_timestamp_ms": 168000,
    },
)
```

If ROI is omitted, the pipeline proposes chart regions. It only proceeds automatically when exactly one ROI proposal exists; ambiguous proposals return `needs_roi_review`.

## Pixel-to-OHLC candidate reconstruction

Provide two or more price-axis labels and two or more time-axis labels. Anchors must refer to the same chart frame and market session. Time values must be timezone-aware UTC or explicit-offset ISO-8601 timestamps.

```python
result = analyze_chart_image(
    "chart-frame.png",
    roi={"x": 120, "y": 80, "width": 1100, "height": 620},
    price_axis_anchors=[
        {"pixel_y": 120, "price": 2050.0},
        {"pixel_y": 520, "price": 2010.0},
    ],
    time_axis_anchors=[
        {"pixel_x": 150, "market_time": "2026-12-08T10:00:00Z"},
        {"pixel_x": 950, "market_time": "2026-12-08T14:00:00Z"},
    ],
    timeframe_seconds=300,
    color_direction_map={
        "bullish_color_candidate": "bullish",
        "bearish_color_candidate": "bearish",
    },
    evidence_path="artifacts/chart-evidence.json",
)
```

The color convention is deliberately explicit. Do not provide it unless the chart theme is known. Monochrome/unknown-direction candles keep open and close as null; high/low remain candidates only.

## MT5 verification

Pass broker history using UTC ISO timestamps and numeric OHLC values:

```python
result = analyze_chart_image(
    "chart-frame.png",
    roi={"x": 120, "y": 80, "width": 1100, "height": 620},
    price_axis_anchors=price_anchors,
    time_axis_anchors=time_anchors,
    timeframe_seconds=300,
    color_direction_map=known_color_convention,
    mt5_candles=mt5_bars,
    price_tolerance=0.05,
    evidence_path="artifacts/chart-evidence.json",
)
```

Only exact UTC bar-open timestamps and all four OHLC fields within the configured absolute price tolerance can produce a verified result. The time-axis fit and timeframe-floor mapping remain candidate assignments, so inspect anchor residuals and chart alignment before trusting them.

## Evidence manifest

The JSON manifest contains:
- source image SHA-256 and byte size,
- geometry candidates and their pixel coordinates,
- optional axis reconstruction and broker comparison,
- video/frame provenance supplied by the caller,
- a content digest and explicit review/verified status.

Evidence writes are atomic. A result is not promoted to verified merely because OCR or geometry succeeded; complete MT5 match counts must agree.

## Current validation boundary

Synthetic tests cover colored candles, hollow monochrome candles, dark backgrounds, ROI offsets, axis mapping, incomplete OHLC, evidence persistence and orchestration. Real chart screenshots from each broker/theme/instrument are still required to establish recall, precision, axis residual limits and acceptable MT5 tolerance. Do not enable automated execution from this output.
