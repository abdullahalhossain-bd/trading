# Automatic Definition Learning Engine

## Purpose and safety contract

The engine learns trader-specific definitions from timestamped transcript evidence. A bare mention such as "BOS" is not a learned definition. It must find rule-bearing language and preserve the exact quote, segment index, timestamp, and optional recording-local speaker attribution.

All extracted definitions start as `research_candidate`. Transcript-only evidence cannot establish chart truth. No candidate is sent to the market-structure detector automatically. Promotion requires labelled out-of-sample validation and an authenticated human approval.

## Supported concept registry

The initial registry includes BOS, CHoCH, MSS, FVG, Order Block, and Liquidity Sweep. It is extensible. The engine tracks these dimensions when explicitly present in the source:

- Swing/pivot reference and broken level.
- Wick versus candle-close language.
- Timeframe tokens (M1, M5, M15, M30, H1, H4, D1, W1, MN1).
- Bullish, bearish, uptrend, downtrend, and range context.
- Candle body/displacement confirmation.
- Explicit negation, exclusions, and exceptions. A wick-only breach rejected unless the candle closes is learned as a candle-close rule, not misclassified as an unsupported exception.
- The detector enforces the currently supported `exclude_range` exception. Unknown exception semantics block approval and detector application rather than being silently ignored.
- Multi-timeframe context when explicitly described.

Missing dimensions remain unknown; the engine does not fill them with generic trading assumptions. Contradictory statements are preserved as separate evidence rather than silently resolved.

## Video pipeline

The `definition_learning` stage runs after transcript analysis. It reads the analyzed transcript segments, extracts rule-bearing concept observations, and writes:

`processed/video_{id}/definition_learning.json`

It persists immutable candidate versions and evidence/example rows. When a nearby persisted `chart_viewport_shift_candidate` exists, its event ID is attached as a temporal visual anchor only; this is not treated as chart confirmation or ground truth. Reprocessing the same source is idempotent. A change in evidence creates a new candidate version. Bare mentions are counted as ignored mentions and do not create candidates.

Speaker attribution is attached only when every evidence segment overlaps exactly one unambiguous persisted diarization speaker. Ambiguous or missing overlaps remain unattributed. Speaker labels remain recording-local. Candidates are source-video scoped by default. Explicit cross-video consolidation is available only when all source candidates share one verified, cross-video-link-enabled speaker profile. It preserves disagreements as conflicts and creates a new research-only version; it never auto-approves the synthesis.

## Database

Alembic revision `0008_definition_learning` creates:

- `definition_candidates`: versioned candidate definitions, conditions, exceptions, dimensions, and status.
- `definition_evidence`: verbatim transcript evidence and timestamps.
- `definition_examples`: positive, negative, and ambiguous examples.
- `definition_validation_runs`: immutable dataset metrics.
- `definition_approvals`: human approval/deprecation decisions.

Apply migrations with `alembic upgrade head`.

## Validation policy

Validation examples must contain independently labelled boolean `detected` and `ground_truth` values. Each immutable validation run stores the dataset ID and SHA-256 fingerprint. The engine reports TP, FP, TN, FN, precision, recall, specificity, and F1 globally and separately by timeframe and trend-context strata. A run passes globally only with at least 30 samples, at least 5 positive and 5 negative examples, precision >= 0.90, recall >= 0.80, and specificity >= 0.90. Human approval additionally requires every supplied timeframe and trend stratum to meet those sample and performance thresholds; unspecified context cannot qualify for approval.

This API scores labels supplied from a held-out dataset; it does not manufacture ground truth. Timeframe and trend context should be stratified in the dataset. Validation sample IDs must be unique. A passing run is still not approval: the reviewer endpoint requires the configured `X-Reviewer-Token` and a sufficiently populated timeframe/trend breakdown.

## API

- `GET /api/v1/definitions/concepts` — concept registry and required learning dimensions.
- `GET /api/v1/definitions` — filter candidates by concept, source video, and status.
- `GET /api/v1/definitions/{id}` — candidate, source evidence, examples, and validation history.
- `GET /api/v1/definitions/{id}/evidence` — verbatim source quotes, timestamps, speaker IDs, and visual event anchors.
- `GET /api/v1/definitions/{id}/examples` — examples and labels.
- `GET /api/v1/definitions/{id}/versions` — candidate versions from the same source video.
- `POST /api/v1/market-structure/analyze` — optionally pass `definition_id` for shadow comparison, or `apply_approved_definition: true` to apply the approved BOS rule to that request only.
- `POST /api/v1/definitions/{id}/validate` — persist metrics for a labelled dataset.
- `POST /api/v1/definitions/{id}/approve` — human approval after a passing validation.
- `POST /api/v1/definitions/{id}/deprecate` — retire a definition.
- `POST /api/v1/definitions/consolidate` — synthesize source-video candidates only when all candidates share one verified, cross-video-link-enabled speaker profile; conflicting dimensions are preserved and the result remains research-only.

## Known limitations and next verification gates

- The first extractor is conservative rule-based transcript triage, not a claim of full semantic understanding. It deliberately ignores concept-only mentions and examines adjacent ASR segments to recover split explanations. The candidate confidence field is a heuristic evidence-coverage score, not a calibrated probability.
- Nearby viewport-shift events are only temporal anchors. Chart frames are not yet automatically adjudicated as positive/negative ground truth by this layer. Human-labelled, real chart datasets are required for meaningful performance claims.
- Approved BOS definitions can be run in per-analysis shadow mode or explicitly applied to a single market-structure API request. Only approved definitions with an unambiguous wick/close rule, supported break direction/swing reference, and matching timeframe/trend context are accepted. Multiple listed trend contexts are treated as accepted alternatives. The detector enforces the supported `exclude_range` exception; unknown exception rules block approval and application rather than being silently ignored. The learned basis is isolated to BOS; CHoCH continues using candle-close confirmation. The default detector remains candle-close based and is not globally changed by learning.
- No accuracy percentage is claimed until representative unseen TradingView/MT5 chart data has been evaluated.
