# Free-only development policy

The platform must remain usable without paid subscriptions, paid APIs, paid AI inference,
paid data vendors, or paid cloud hosting.

## Required principles

1. Local-first: core ingestion, storage, analysis, backtesting and safety controls run on the
   user's own Windows/Linux machine wherever technically practical.
2. Open-source first: prefer actively maintained projects with licenses compatible with
   this repository's intended distribution and deployment.
3. No mandatory SaaS: no paid hosted model, hosted database, hosted queue, hosted storage,
   or third-party execution service may be a required dependency.
4. Cost transparency: before adding any optional service, document whether it is free,
   its free-tier limits, data/privacy implications, and what happens when limits are reached.
5. Offline degradation: core records, audit history, strategy research and local backtests
   must remain accessible without an internet connection.
6. No hidden billing: do not add dependencies that can incur usage charges without explicit
   user approval.

## Candidate local/open-source components

| Need | Candidate | License to re-check before adoption |
|---|---|---|
| Video/audio demux and frame extraction | FFmpeg | LGPL/GPL depending on build configuration |
| Image and chart processing | OpenCV | Apache-2.0 |
| OCR | PaddleOCR | Apache-2.0 (verify model/data licenses separately) |
| Speech transcription | Whisper | MIT |
| Local model ecosystem | Hugging Face Transformers | Apache-2.0 |
| Backtesting research | VectorBT / Backtrader | Verify exact edition and license; do not assume all editions are permissive |

A repository's code license does not automatically cover downloaded model weights,
training datasets, fonts, codecs, or third-party dependencies. Review each component
before distribution or production use.

## Explicitly not allowed as required dependencies

- Paid LLM or speech/image/video API subscriptions
- Paid market-data subscriptions
- Paid cloud compute, managed databases, object storage or hosting
- Paid automation or monitoring services

MT5 connectivity uses the user's installed MetaTrader terminal and broker account. Broker
fees, spreads, commissions, swaps and market-data conditions are external trading costs,
not software subscription fees; they must still be accounted for by risk controls.
