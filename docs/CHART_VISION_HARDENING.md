# Chart Vision Hardening

## Scope of this first implementation slice

This change adds an optional PaddleOCR 3 adapter without changing the default
Tesseract pipeline. The adapter is lazy-loaded, CPU-only, returns normalized
text/confidence/geometry observations, and labels all output as unverified.

Reference implementations and documentation:

- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
- PaddleOCR quick start: https://www.paddleocr.ai/main/en/quick_start.html
- PaddleOCR installation: https://www.paddleocr.ai/main/en/version3.x/installation.html
- OpenCV: https://github.com/opencv/opencv
- image2ohlc (algorithm reference only): https://github.com/VeinDevTtv/image2ohlc

The image2ohlc repository is a TypeScript/Node-oriented project. Its design ideas
can inform chart segmentation and calibration, but it is not imported as a
runtime dependency. Its README's accuracy statements have not been independently
validated against our broker data.

## Why PaddleOCR is optional

PaddleOCR 3 requires a compatible inference engine. The official installation
guide distinguishes the PaddleOCR package from the PaddlePaddle inference
runtime. Windows, Python 3.13, and CPU wheel availability must be verified in
the target environment before making it a required project dependency.

Use a separate virtual environment for the first benchmark so the existing
Python 3.13 application environment and Tesseract installation remain intact.
Follow the current official CPU installation instructions for the exact
supported Python/platform combination:

https://www.paddleocr.ai/main/en/version3.x/installation.html

Do not install `paddleocr[all]` for this task; the document-processing extras
are not required for ordinary chart text OCR.

## Current integration status

- Implemented: `video.paddle_ocr.PaddleOCRAdapter`.
- Implemented: lazy initialization and CPU-only configuration.
- Implemented: normalized word text, confidence, and bounding boxes.
- Implemented: unit tests using a mocked PaddleOCR runtime.
- Not yet implemented: selecting PaddleOCR through the video processing API.
- Not yet implemented: running PaddleOCR and Tesseract side-by-side on the same
  labeled chart-frame benchmark.
- Not yet implemented: chart-region-specific OCR crops or OCR-based market
  symbol/timeframe/date acceptance.
- Not yet implemented: automatic candle segmentation or OHLC reconstruction.

## Benchmark protocol

Use a small, manually reviewed sample of chart frames from multiple videos.
Record ground truth for visible symbol, timeframe, price labels, and time labels.
Run Tesseract and PaddleOCR on the exact same image files and compare:

- Character/word error rate for labels.
- Exact-match rate for symbol and timeframe.
- Numeric price-label error rate.
- Bounding-box overlap for labels.
- CPU inference latency and peak memory.
- Empty/low-confidence output rate.

Do not select a provider based only on mean OCR confidence. Confidence values
from different OCR engines are not directly calibrated or comparable.

## Next hardening steps

1. Add chart-frame quality scoring and multiple preprocessing variants.
2. Detect chart, price-axis, and time-axis regions before OCR.
3. Keep OCR output as evidence candidates; require cross-source confirmation.
4. Add robust price-axis calibration with residual/outlier rejection.
5. Add visual candle-body/wick detection and synthetic-image tests.
6. Make processing jobs restart-safe with a durable queue or persisted job lease.
7. Benchmark on video #3 only after its processing status and extracted frames
   have been inspected.
