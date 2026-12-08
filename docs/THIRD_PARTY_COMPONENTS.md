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
