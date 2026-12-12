# Three-step Trading Intelligence Platform completion plan

This plan groups the eight Video Intelligence phases into three dependency-ordered
delivery steps. A phase is not complete merely because its module exists; each step
requires integration, automated verification, operational evidence, and explicit
limitations.

## Step 1 — Core Video Intelligence (Phases 1–3)

Scope:
- Secure media ingestion: upload streaming, extension and byte limits, FFprobe validation,
  YouTube host allowlisting, immutable source files, checksums, durable job enqueue,
  worker leases, retries, and stage recovery.
- Transcript and ASR quality: bounded audio extraction/chunking, Faster-Whisper,
  multilingual detection, VAD, checkpoint recovery, word-level alignment, transcript
  quality diagnostics, Qwen full-segment coverage, and reproducible WER/CER/latency/RSS
  benchmarks.
- Chart vision and Zone provenance: OpenCV image quality/region/geometry, OCR price
  candidates, robust price-axis calibration, conservative Zone memory, frame hashes,
  speech/visual evidence, and labelled-pair false-positive benchmarks.

Implementation added in this delivery:
- Faster-Whisper word-level timestamps are now enabled by default through
  `SPEECH_WORD_TIMESTAMPS` / the `speech_word_timestamps` setting. They are stored in
  each segment as source-video-relative milliseconds, with language, chunk index, and
  word confidence where available.
- Word-alignment options are part of the ASR checkpoint identity. Old segment-only
  checkpoints cannot be silently reused as if they contained aligned words.
- Transcript quality now reports word count, aligned-segment count, and alignment
  coverage; incomplete alignment is a review warning, not a fabricated success.
- The ASR pipeline version is bumped to invalidate incompatible checkpoints.
- The speech benchmark can enable or disable word alignment to measure the accuracy /
  latency trade-off on the target machine.
- FFprobe non-finite or non-positive duration values now become unavailable metadata and
  are rejected by media validation rather than causing an unhandled overflow.

Step 1 verification gates:
- Full GitHub Actions test, lint, and format workflow passes.
- Upload-to-worker tests cover supported containers, corrupt/oversize inputs, duplicate
  uploads, durable enqueue, worker restart, and stage recovery.
- ASR tests cover segment and word timestamp offsets, checkpoint identity/recovery,
  concurrency, memory admission, and transcript quality.
- Vision tests cover image quality, region detection, OCR/calibration hardening, Zone
  memory positive/negative pairs, and evidence provenance.
- Target-machine benchmark on representative real TradingView videos reports WER/CER
  against a human-reviewed reference, word alignment coverage, real-time factor, model
  load/inference time, Qwen coverage/latency, OCR/price-axis quality, Zone false-positive
  rate, and peak RSS.

Current Step 1 status: implementation and automated CI verification are complete.
The latest GitHub Actions run passed 595 tests, Ruff lint, and Ruff formatting. The
repository contains synthetic and FFmpeg-backed integration fixtures, but those do not
replace the target Windows machine's real TradingView dataset. Real-media ASR/Qwen
latency, human-reference WER/CER, OCR calibration quality, and labelled Zone-memory
false-positive measurements remain the final Step 1 acceptance gate. Do not claim a
real-data accuracy or zero-false-positive result until the labelled manifest and
benchmark report exist.

## Step 2 — Market Intelligence and Detector Lifecycle (Phases 4–6)

Scope:
- Establish recording-time anchors, chart timezone, broker/server timezone, symbol,
  timeframe, and candle identity before matching video events to MT5 rates.
- Verify candle OHLC and candle boundaries against MT5 history; keep unknown or
  ambiguous mappings unverified.
- Add authenticated reviewer identity, append-only corrections, versioned evidence,
  durable correction-triggered reanalysis, and review UI/API contracts.
- Complete the pattern registry, exact user-approved I-BOS definition, positive and
  negative labelled examples, held-out evaluation, sandbox soak, shadow mode, rollback,
  and explicit human activation.
- Keep Qwen as a research/reconciliation assistant; deterministic market-data checks
  and human approval remain authoritative.

Exit gates:
- Historical candle fixtures plus broker-connected MT5 verification.
- Timezone/DST, missing candles, duplicate candles, symbol aliases, and broker offset
  regression tests.
- Correction/reanalysis integration and authorization tests.
- Held-out precision, recall, specificity, unknown coverage, and false-positive reports;
  no detector activation from model-generated code.

## Step 3 — Live Pipeline and Production Readiness (Phases 7–8)

Scope:
- Continuous live capture with bounded rolling segments, source PTS, receive UTC,
  checksums, and concurrent audio/ASR, frame/OCR/vision, and broker-feed processing.
- Normalize clocks and event-time, enforce modality freshness/skew limits, use watermarks
  for late events, and implement backpressure, reconnect, and graceful shutdown.
- Add resource budgets, structured logs, metrics, tracing, durable recovery, backup/restore,
  real-video benchmark suite, and long-running soak tests.
- Keep strategy output research/paper-only unless a separate, explicit risk and execution
  authorization process is completed.

Exit gates:
- Live-stream reconnect, clock-skew, late-event, queue-saturation, and process-crash tests.
- Multi-hour soak on target hardware with bounded RAM, CPU, disk, and queue depth.
- Production deployment, backup/restore rehearsal, monitoring alerts, and rollback
  verification.
- No unresolved critical security or data-integrity defects.

## Safety invariants

- AI interpretations and Qwen outputs are hypotheses, not verified market facts.
- Video playback timestamps are not market timestamps without a verified recording-time
  anchor and clock-domain conversion.
- Zone reuse requires matching symbol, timeframe, price-scale calibration, geometry,
  and unambiguous memory identity; uncertain matches fail closed.
- Human corrections are append-only; original AI evidence is never overwritten.
- No video interpretation or detector is allowed to place broker orders.
