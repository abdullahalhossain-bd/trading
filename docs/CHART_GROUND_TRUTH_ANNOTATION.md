# Chart ground-truth annotation guide

## Purpose

This annotation format separates what is visible in a chart from what the presenter says about it. It is designed for manually reviewed frames and transcript evidence. It does not create trading signals or authorize zone reuse.

## Important distinction

A liquidity sweep is a **price-action event**, not simply a horizontal line. Annotate the wick extreme and the swept swing level separately when both are visible:

- `liquidity_sweep`: event-level label; include direction (`buy_side` or `sell_side`), wick extreme, swept level (if visually measurable), and transcript evidence.
- `wick_extreme`: candle geometry (upper/lower wick endpoint).
- `fib_level`: a drawn Fibonacci line with its displayed ratio (for example 1.0, 0.6, 0.0). Record both anchors if they can be identified. Do not infer anchor direction from the ratio alone.
- `manual_horizontal_level`: manually drawn horizontal structure/POI whose meaning is not established by pixels alone.
- `current_price_line`, `crosshair`, `gridline`, `ui_overlay`: visual distractors, not structural zones.

A Fib 0.6 line is not automatically a liquidity sweep or a support/resistance zone. A sweep label requires price-action context (prior swing/liquidity level, wick penetration, and rejection/return), supported by chart evidence and/or timestamp-aligned transcript.

## Transcript evidence

Store exact short transcript excerpts and timestamps when available. Keep ASR text as evidence, not unquestioned truth: terms such as sweep, wick, Fib, POI, liquidity, and inducement can be mistranscribed. Preserve the raw excerpt and normalized interpretation separately.

The video_3 transcript contains relevant teaching cues including the speaker identifying a sweep with a large wick, marking 60%, and later explaining 60% Fib usage on candle wicks. Those statements are useful search anchors, but do not by themselves identify which of the supplied frame files contains each drawing. Link a statement to a frame only after checking the frame timestamp / video timeline.

## Annotation JSON contract

Top-level fields:
- `schema_version`: integer, currently 1.
- `video_id`: optional stable video identifier.
- `frames`: array of frame records.

Each frame record:
- `frame`: image filename or project-relative path.
- `timestamp_ms`: optional video timestamp; do not substitute frame number unless the extraction FPS/timeline is verified.
- `annotations`: array of visual/event annotations.

Annotation fields:
- `id`: unique within the frame.
- `kind`: one of the kinds listed above.
- `y_normalized`: optional vertical position in [0, 1], measured from the full image top.
- `tolerance_normalized`: optional measurement tolerance.
- `ratio`: optional Fib ratio, e.g. 0.6.
- `direction`: optional sweep direction.
- `wick_extreme_y_normalized`, `swept_level_y_normalized`: optional sweep geometry.
- `fib_anchor_1_y_normalized`, `fib_anchor_2_y_normalized`: optional Fib anchors.
- `transcript_evidence`: optional array of objects with `start_ms`, `end_ms`, and `text`.
- `review_status`: use `verified`, `uncertain`, or `needs_more_context`.

Do not fabricate coordinates, timestamps, Fib anchors, or frame-to-transcript links. Leave unknown values null and mark the annotation uncertain.

## Evaluation policy

Only `fib_level` and `manual_horizontal_level` annotations with a measured `y_normalized` are eligible for the horizontal-line detector's first-pass precision/recall calculation. Sweep events and wick extremes are evaluated by a separate event/geometry evaluator; counting them as horizontal-line targets would distort detector metrics.

Current-price lines, crosshairs, gridlines, and UI overlays are negative/distractor labels. A detector match against one of these is not a true zone detection.

All results remain research-only and human-review-only. Do not use these annotations to enable zone reuse or trading execution.
