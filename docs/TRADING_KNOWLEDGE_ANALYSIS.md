# Synchronized transcript, chart and trading-knowledge analysis

## Intended processing order

1. Ingest the video and preserve source-relative timestamps and source-frame PTS.
2. Transcribe audio locally and analyze timestamped transcript segments while frames are processed.
3. Inspect sampled frames locally for chart geometry, OCR labels, candles and drawings.
4. Align transcript segments with nearby frame/OCR observations using the shared media timeline. Temporal proximity is a retrieval hint, not proof that a frame depicts what the speaker says.
5. Retrieve matching concepts from the project-owned SMC/ICT knowledge reference.
6. When market-time mapping, broker symbol and timeframe are known, fetch historical OHLCV and run causal internal/external structure analysis on fully closed candles.
7. Ask an optional vision model only for ambiguous/conflicting visual evidence. Local Ollama is the default; OpenRouter is an explicitly selected alternative.
8. Store all observations, references, explanations and unresolved conflicts in the research report. Do not silently turn model explanations into ground truth.

After frame extraction, local ASR and multimodal frame/chart analysis run concurrently. Transcript terminology analysis starts as soon as ASR finishes while frame analysis continues. The evidence ledger is their synchronized join point. Long-running model calls must not block local transcript/frame processing.

## Project-owned knowledge

The existing `trading_intelligence.market_structure` engine already implements:
- Confirmed HH/HL/LH/LL and equal-high/equal-low pivots.
- Close-based BOS and CHoCH after pivot confirmation.
- Three-candle FVG candidates and mitigation state.
- Last-opposing-candle order-block candidates and invalidation state.
- Buy-side/sell-side liquidity pools and wick-through/rejection-close sweep candidates.
- Prior-only ATR displacement candidates.
- Ordered sweep -> displacement -> structure-break inducement sequences.

`video/knowledge_context.py` is the transcript-facing concept reference. It supplies definitions, required evidence and false-positive checks, and links spoken concept mentions to nearby frame/OCR records. It never claims that a spoken term is visually confirmed.

`video/market_structure_context.py` applies the existing OHLC engine at two explicit scales:
- Internal: 1 left / 1 right confirmed pivots; smaller-scale BOS candidates are labelled I-BOS candidates.
- External: 3 left / 3 right confirmed pivots.
- MSS is only a candidate when an opposing-side sweep, same-direction displacement and subsequent CHoCH occur in that order.
- Premium/discount is calculated only from explicitly supplied dealing-range anchors.
- Fibonacci retracement values are calculated only from two explicit swing anchors and supplied ratios.

These are project heuristics, not universal ICT definitions. Strategy-specific rules should override generic definitions. The project does not yet infer Fibonacci anchors from a ratio label; explicit swing anchors are required.

## Exact chart price levels

A chart level's exact price must come from the visible chart price axis, not from a candle close:
1. OCR the right-side axis labels with their pixel Y positions.
2. Reject duplicate/conflicting rows and outliers; require at least three distinct, vertically separated anchors.
3. Fit the price-per-pixel mapping and retain residuals, inlier ratio and rejected anchors.
4. Convert the detected horizontal line's normalized pixel Y to a price candidate using the calibrated axis mapping. The mapping is applied to horizontal geometry and AI-described zone coordinates without overwriting the original model/OCR values.
5. Require human visual review before treating the mapping as verified.

The current calibration is linear. Logarithmic scales, chart rescaling, cropped axes, mixed panels and non-price overlays must be detected or left unresolved; do not force a linear mapping.

Historical candles are independent time-aligned context. They can corroborate the price/time region and show OHLC movement, but they cannot replace axis calibration or supply an exact price for an arbitrary drawn line. Exact drawn-level candidates come from the chart's calibrated right price axis. Use the previous fully closed candle for no-look-ahead comparisons. The candle containing the frame timestamp is context only because its final high/low/close may occur later.

## AI policy

- Default: local Ollama with `qwen3-vl:8b`; no API key or hosted inference is required.
- Install Ollama 0.12.7 or newer, then run `ollama pull qwen3-vl:8b`.
- Configure `VIDEO_MUSE_BACKEND=ollama`, `OLLAMA_BASE_URL=http://127.0.0.1:11434`, and `OLLAMA_VISION_MODEL=qwen3-vl:8b`.
- Optional: OpenRouter only when `VIDEO_MUSE_BACKEND=openrouter` is explicitly configured and its key is supplied.
- AI is called only for a bounded sample of ambiguous frames.
- Model explanations must include evidence/uncertainty and are never ground truth, calibration authorization or Zone Memory authorization.

## Evidence status

Every concept report retains the original transcript text, ASR quality, frame source IDs, timestamps, evidence status, and unresolved state. A nearby frame is not semantic corroboration by itself. The report remains research-only; strategy validation, backtesting, paper trading and live execution have separate gates.
