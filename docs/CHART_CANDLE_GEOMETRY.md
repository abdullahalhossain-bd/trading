# Candlestick Pixel Geometry

The optional detector is available from:

```python
from trading_intelligence.video.candle_geometry import extract_candle_geometry

result = extract_candle_geometry(
    "chart-frame.png",
    roi={"x": 120, "y": 80, "width": 1100, "height": 620},
)
```

The ROI must be supplied in original-frame pixels when the chart area is known. If omitted, the entire image is scanned, which increases false-positive risk from titles, indicators, and overlays.

Each returned candle is a pixel-geometry candidate with:
- x bounds and x center,
- high/low pixel y coordinates,
- optional body top/bottom pixel y coordinates,
- a tentative red/green color classification,
- explicit unresolved/review status.

Pixel y increases downward. Convert pixel y to price only with an independently calibrated price axis. Convert x to market time only with a separately established chart-time mapping. Do not use candidate order as a substitute for verified timestamps.

## Current scope

- Detects saturated colored pixels in HSV space, including common red/green themes.
- Rejects excessively wide groups and short noise components.
- Returns coordinates in the original source image, even when an ROI is used.
- Does not claim support for monochrome candles, Heikin-Ashi semantics, Renko, hollow/outline-only styles, or arbitrary overlays.
- Does not generate verified OHLC or trade signals.

The synthetic tests cover red/green candles, wick/body geometry, ROI coordinate offsets, invalid images, and out-of-bounds ROIs. Real-video validation across chart themes and broker symbols remains required.
