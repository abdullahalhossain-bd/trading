from __future__ import annotations

from typing import Any


def _scores(true_positive: int, false_positive: int, false_negative: int) -> dict[str, float | int]:
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _match_by_distance(
    expected: list[dict[str, Any]],
    observed: list[dict[str, Any]],
    *,
    expected_key: str,
    observed_key: str,
    tolerance: float,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int, int]:
    pairs = []
    for expected_item in expected:
        for observed_item in observed:
            try:
                expected_value = float(expected_item[expected_key])
                observed_value = float(observed_item[observed_key])
                distance = abs(expected_value - observed_value)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if distance <= tolerance:
                pairs.append((distance, expected_item, observed_item))
    pairs.sort(key=lambda item: item[0])
    used_expected: set[int] = set()
    used_observed: set[int] = set()
    matches = []
    for _, expected_item, observed_item in pairs:
        expected_id, observed_id = id(expected_item), id(observed_item)
        if expected_id in used_expected or observed_id in used_observed:
            continue
        used_expected.add(expected_id)
        used_observed.add(observed_id)
        matches.append((expected_item, observed_item))
    return matches, len(expected) - len(matches), len(observed) - len(matches)


def evaluate_chart_frame(
    annotation: dict[str, Any],
    calibration: dict[str, Any],
    *,
    axis_y_tolerance_px: float = 8.0,
    axis_price_tolerance: float = 0.5,
    candle_x_tolerance_px: float = 12.0,
) -> dict[str, Any]:
    """Compare unverified detector candidates with manually labelled frame truth.

    The annotations are the reference labels. This evaluator does not promote
    detector output to verified market data or trading signals.
    """
    expected_ticks = annotation.get("axis_ticks", [])
    observed_ticks = calibration.get("ticks", [])
    tick_matches, missed_ticks, extra_ticks = _match_by_distance(
        expected_ticks,
        observed_ticks,
        expected_key="y_px",
        observed_key="y_px",
        tolerance=axis_y_tolerance_px,
    )
    accepted_tick_matches = []
    for expected, observed in tick_matches:
        try:
            price_error = abs(float(expected["price"]) - float(observed["price"]))
        except (KeyError, TypeError, ValueError, OverflowError):
            price_error = float("inf")
        if price_error <= axis_price_tolerance:
            accepted_tick_matches.append((expected, observed))
        else:
            missed_ticks += 1
            extra_ticks += 1

    expected_candles = annotation.get("candles", [])
    observed_candles = calibration.get("price_candidates", [])
    candle_matches, missed_candles, extra_candles = _match_by_distance(
        expected_candles,
        observed_candles,
        expected_key="x_px",
        observed_key="candle_x_px",
        tolerance=candle_x_tolerance_px,
    )
    high_errors = []
    low_errors = []
    for expected, observed in candle_matches:
        try:
            high_errors.append(
                abs(float(expected["high_price"]) - float(observed["high_price_candidate"]))
            )
            low_errors.append(
                abs(float(expected["low_price"]) - float(observed["low_price_candidate"]))
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            missed_candles += 1
            extra_candles += 1

    valid_candle_matches = len(high_errors)
    candle_scores = _scores(
        valid_candle_matches,
        extra_candles,
        missed_candles,
    )
    return {
        "frame": annotation.get("frame"),
        "market": annotation.get("market"),
        "timeframe": annotation.get("timeframe"),
        "detector_status": calibration.get("status"),
        "axis_tick_detection": _scores(
            len(accepted_tick_matches),
            extra_ticks,
            missed_ticks,
        ),
        "axis_tick_mean_absolute_price_error": (
            round(
                sum(
                    abs(float(expected["price"]) - float(observed["price"]))
                    for expected, observed in accepted_tick_matches
                )
                / len(accepted_tick_matches),
                6,
            )
            if accepted_tick_matches
            else None
        ),
        "candle_detection": candle_scores,
        "candle_high_mean_absolute_error": (
            round(sum(high_errors) / len(high_errors), 6) if high_errors else None
        ),
        "candle_low_mean_absolute_error": (
            round(sum(low_errors) / len(low_errors), 6) if low_errors else None
        ),
        "interpretation_status": "offline_validation_against_manual_annotations",
    }
