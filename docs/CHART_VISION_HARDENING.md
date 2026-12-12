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

## Current implementation status

- Implemented: `video.paddle_ocr.PaddleOCRAdapter`, lazy CPU initialization,
  normalized text, confidence, and bounding-box observations.
- Implemented: OpenCV chart-frame quality metrics and in-memory grayscale,
  CLAHE, adaptive-threshold, and Otsu variants.
- Implemented: heuristic chart-region rectangle candidates from line geometry.
  These are review candidates, not a learned chart classifier.
- Implemented: robust price-axis linear calibration with pair-consensus
  outlier rejection and residual diagnostics.
- Implemented: synthetic-image and mocked-runtime tests for these modules.
- Not yet implemented: selecting PaddleOCR through the video processing API.
- Not yet implemented: side-by-side PaddleOCR/Tesseract benchmark on labeled
  real chart frames.
- Not yet implemented: automatic price-axis and time-axis label-to-region
  association.
- Not yet implemented: visual candle body/wick segmentation and OHLC
  reconstruction.
- Not yet implemented: persisted calibration/reconstruction evidence in the
  API/database workflow.
- Not yet implemented: restart-safe processing via durable queue or job lease.

## Running the OCR benchmark

Create a UTF-8 JSONL manifest with one reviewed frame per line. Paths are
relative to the manifest file; optional fields can be omitted:

```json
{"image":"frames/frame_001.png","ground_truth":{"text":"XAUUSDm M15 2345.60 2340.10","symbol":"XAUUSDm","timeframe":"M15","price_labels":["2345.60","2340.10"],"boxes":[{"text":"XAUUSDm","box":[12,8,94,28]}]}}
```

Install only the providers you want to compare, then run from the repository
root:

```powershell
pip install -e ".[ocr,video]"
python -m trading_intelligence.video.ocr_benchmark --manifest data/ocr_labels.jsonl --engines tesseract,paddleocr --variants original,grayscale,clahe,adaptive_threshold,otsu_threshold
```

PaddleOCR must be installed separately with a PaddlePaddle CPU runtime that
matches the host Python/platform, following the official installation guide.
If PaddleOCR is not installed, its samples are recorded as failed; Tesseract
results remain available. Reports are written to
`data/ocr_benchmark/records.json`, `records.csv`, and `summary.json`.
A benchmark run does not alter video processing or persist OCR output as
verified market evidence.

## Benchmark protocol

Use a manually reviewed sample of chart frames from multiple videos. Record
ground truth for visible symbol, timeframe, price labels, and time labels. Run
Tesseract and PaddleOCR on the exact same image files and compare:

- Character/word error rate for labels.
- Exact-match rate for symbol and timeframe.
- Numeric price-label error rate.
- Bounding-box overlap for labels.
- CPU inference latency and peak memory.
- Empty/low-confidence output rate.

Do not select a provider based only on mean OCR confidence. Confidence values
from different OCR engines are not directly calibrated or comparable.

## Next hardening steps

1. Integrate the region candidates and preprocessing variants into a
   deterministic OCR benchmark harness.
2. Associate OCR boxes with price-axis and time-axis regions.
3. Keep OCR output as evidence candidates; require cross-source confirmation.
4. Add candle body/wick segmentation with synthetic and real-frame benchmarks.
5. Make processing jobs restart-safe with a durable queue or persisted job
   lease, and add stage-level heartbeat/progress persistence.
6. Benchmark on video #3 only after its processing status and extracted frames
   have been inspected.
