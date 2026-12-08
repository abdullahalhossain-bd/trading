# Third-party component register

This file tracks upstream components evaluated for the free-only platform. Star counts are
point-in-time estimates from GitHub on 2026-12-08 and will change; verify live counts before
using them in external documentation.

| Component | Upstream | Stars (approx. snapshot) | Code license | Role |
|---|---|---:|---|---|
| OpenCV | https://github.com/opencv/opencv | 91.9k | Apache-2.0 | Local frame/image analysis |
| PaddleOCR | https://github.com/PaddlePaddle/PaddleOCR | 94.0k | Apache-2.0 | Planned chart OCR |
| Whisper | https://github.com/openai/whisper | 114.4k | MIT | Multilingual speech model family |
| faster-whisper | https://github.com/SYSTRAN/faster-whisper | Verify live | MIT | Current local speech inference adapter |
| whisper.cpp | https://github.com/ggml-org/whisper.cpp | Verify live | MIT | Alternative local C/C++ inference runtime |
| FFmpeg | https://github.com/FFmpeg/FFmpeg | 69.1k | LGPL by default; optional GPL components | Media probing, frame/audio extraction |

## Integration approach

The platform uses upstream tools through documented Python or command-line APIs instead of
copying large upstream source trees. The current speech integration uses faster-whisper's
Python API. This keeps attribution and license obligations manageable and allows independent
security updates.

## License and model cautions

- FFmpeg's effective license depends on build options and linked external libraries. Inspect
  the exact installed build before redistributing it.
- faster-whisper's package license and the downloaded Whisper model assets are separate items;
  review model and dataset terms before redistribution.
- OpenCV/PaddleOCR source licenses do not automatically determine downloaded model weights,
  datasets or other assets.
- Review model, tokenizer, dataset and binary licenses separately before distribution.
- This register is engineering documentation, not legal advice.


## Chart-vision and price-action repositories evaluated (2026-12-08)

The following repositories were inspected before the chart-region and candle-geometry work.
Star counts are a point-in-time GitHub API snapshot, not a quality or accuracy score.

| Repository | Stars (snapshot) | License | Relevant approach | Decision |
|---|---:|---|---|---|
| [pandas-ta-classic](https://github.com/xgboosted/pandas-ta-classic) | 495 | MIT | Native OHLC candlestick patterns and technical indicators; active Python library | Candidate for later MT5/OHLC validation, not pixel parsing |
| [stock-pattern](https://github.com/BennyThadikaran/stock-pattern) | 421 | GPL-3.0 | OHLC-based geometric chart patterns including harmonic structures | Study algorithms only; do not copy code into this project without a GPL compatibility decision |
| [ChartScanAI](https://github.com/Omar-Karimov/ChartScanAI) | 190 | MIT | YOLOv8 image-level chart pattern classification; training data generated from plotted OHLC charts and annotated | Reference for a future learned visual-pattern detector; not a candle-body/wick parser |
| [chart_patterns](https://github.com/zeta-zetra/chart_patterns) | 131 | No license file confirmed | OHLC-based doubles, flags, head-and-shoulders, triangles and pennants | Research only; do not copy or redistribute code without an explicit license |
| [ChartSense](https://github.com/Harsh-617/ChartSense) | 1 | MIT | PyTorch image-level pattern classification with GradCAM | Small research reference, not a production dependency |
| [chart-info-detector](https://github.com/StephanAkkerman/chart-info-detector) | 1 | MIT | YOLO detection of symbol title and last-price UI regions | Narrow UI-detection reference |

### How these projects influence our design

- **Video pixels and broker OHLC are separate evidence channels.** OpenCV-based chart-region/candle geometry remains a visual observation; pandas-ta-classic and stock-pattern style algorithms are only applicable after reliable OHLC has been obtained from MT5 or calibrated from the chart.
- **No pattern label is a trade signal by itself.** ChartScanAI's two-class Buy/Sell output is not adopted as an execution decision. Any learned detector will need trader-video labels, market synchronization, out-of-sample evaluation and independent risk approval.
- **No third-party pattern code has been copied or added as a runtime dependency in this milestone.** We use documented OpenCV APIs and our own conservative implementation. Re-check upstream licenses, datasets and model-weight terms before any later integration.
