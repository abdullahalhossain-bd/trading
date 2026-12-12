# Open-source reference review

This review uses upstream repositories as design references, not as code to
copy wholesale. The platform remains a broker-agnostic research system and
does not inherit exchange-specific execution assumptions.

| Layer | Reference | Pattern to adopt selectively |
|---|---|---|
| Strategy research and backtesting | https://github.com/freqtrade/freqtrade | Separate strategy logic from backtest execution; make fees, protections, and reproducibility explicit. |
| Vectorized research | https://github.com/polakowo/vectorbt | Keep large parameter experiments separate from the conservative event-driven fill simulator; report assumptions and avoid look-ahead. |
| Video scene detection | https://github.com/Breakthrough/PySceneDetect | Scene/shot boundaries can prioritize expensive frame analysis, but must not replace chart-event detection. |
| OCR/chart extraction | https://github.com/PaddlePaddle/PaddleOCR | Treat text detection and recognition as separate stages and evaluate with labelled samples. |
| Speech processing | https://github.com/SYSTRAN/faster-whisper | Use VAD/batched inference controls and retain timestamped segment provenance. |
| Data validation | https://github.com/unionai-oss/pandera | Validate data at ingestion boundaries and return actionable quality reports; current core remains dependency-light. |
| Workflow orchestration | https://github.com/PrefectHQ/prefect | Add retries, observability and resumable tasks only when long-running workloads justify an orchestrator. |

## Implemented from this review

- Added a normalized multi-timeframe bundle builder between per-timeframe MT5
  imports and the existing strategy research CLI.
- Added structural checks for schema version, candle counts, UTC timestamps,
  matching timeframe keys, positive intervals, and consistent declared broker
  timezone.
- Included interval-gap audit output and explicitly preserved zero synthetic
  candles.
- Added focused tests and a reproducible command guide.

## Deliberately not adopted

- No wholesale trading bot framework or exchange-specific execution engine:
  the target includes MT5/broker research and video evidence, not only crypto.
- No vectorized backtest replacement for the conservative OHLC simulator.
- No new OCR, ASR, scene-detection, dataframe, or workflow dependency without
  labelled benchmark evidence and a measured performance/accuracy benefit.
- No live order execution. Paper trading and broker calibration remain later
  acceptance gates.

## Remaining evidence gates

The repository cannot establish the user's broker timezone/DST policy, symbol
identity, candle timestamp semantics, spread/commission/swap, or video-to-market
alignment from source code alone. Those require real broker exports, source
recordings, and labelled ground truth.
