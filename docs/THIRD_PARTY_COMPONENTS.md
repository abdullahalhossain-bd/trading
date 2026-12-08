# Third-party component register

This file tracks upstream components evaluated for the free-only platform. Star counts are
a point-in-time snapshot from GitHub on 2026-12-08 and will change.

| Component | Upstream | Stars (snapshot) | Code license | Planned role |
|---|---|---:|---|---|
| OpenCV | https://github.com/opencv/opencv | 91,896 | Apache-2.0 | Local frame/image analysis |
| PaddleOCR | https://github.com/PaddlePaddle/PaddleOCR | 93,987 | Apache-2.0 | OCR for chart text, price, SL/TP and timeframe |
| Whisper | https://github.com/openai/whisper | 114,416 | MIT | Local speech transcription |
| FFmpeg | https://github.com/FFmpeg/FFmpeg | 69,114 | LGPL by default; optional GPL components | Video/audio demux, probing and frame extraction |

## Integration approach

We use upstream tools through documented command-line or Python APIs rather than copying
large upstream source trees into this repository. This keeps upstream attribution and license
obligations manageable and lets us update security fixes independently.

## License cautions

- FFmpeg's effective license depends on build options and linked external libraries. Inspect
  the exact installed build before redistributing it.
- OpenCV and PaddleOCR source code licenses do not automatically determine the licenses of
  downloaded model weights, datasets or other assets.
- Whisper's MIT code license does not mean every third-party model or dataset is covered.
- Review model, tokenizer, dataset and binary licenses separately before distribution.
- This register is engineering documentation, not legal advice.
