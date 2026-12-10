"""Build validated multi-timeframe bundles from normalized broker OHLC imports."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from trading_intelligence.market_data_import import (
    MarketDataImportError,
    audit_candle_series,
)


class MarketDataBundleError(ValueError):
    """Raised when imported timeframe datasets cannot form one research bundle."""


def _validate_utc_candles(
    timeframe: str,
    imported: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if imported.get("schema_version") != "broker_ohlc_v1":
        raise MarketDataBundleError(
            f"{timeframe}: expected normalized broker_ohlc_v1 import output."
        )
    candles = imported.get("candles")
    if not isinstance(candles, list) or len(candles) < 2:
        raise MarketDataBundleError(f"{timeframe}: at least two candles are required.")
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise MarketDataBundleError(f"{timeframe}: candle {index} must be an object.")
        raw = candle.get("timestamp")
        if not isinstance(raw, str):
            raise MarketDataBundleError(f"{timeframe}: candle {index} has no timestamp.")
        try:
            stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise MarketDataBundleError(
                f"{timeframe}: candle {index} timestamp is not ISO-8601."
            ) from exc
        if stamp.tzinfo is None or stamp.utcoffset() != UTC.utcoffset(stamp):
            raise MarketDataBundleError(
                f"{timeframe}: candle {index} timestamp must be UTC."
            )
    if imported.get("candle_count") != len(candles):
        raise MarketDataBundleError(f"{timeframe}: candle_count does not match candles.")
    return candles


def build_multi_timeframe_bundle(
    imports_by_timeframe: Mapping[str, Mapping[str, Any]],
    *,
    timeframe_seconds: Mapping[str, int],
    symbol: str,
    source_id: str,
) -> dict[str, Any]:
    """Combine normalized imports without resampling or synthesizing candles."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise MarketDataBundleError("symbol must be a non-empty string.")
    if not isinstance(source_id, str) or not source_id.strip():
        raise MarketDataBundleError("source_id must be a non-empty string.")
    if not isinstance(imports_by_timeframe, Mapping) or not imports_by_timeframe:
        raise MarketDataBundleError("At least one imported timeframe is required.")
    if set(imports_by_timeframe) != set(timeframe_seconds):
        raise MarketDataBundleError(
            "imports_by_timeframe and timeframe_seconds must contain identical keys."
        )

    candles_by_timeframe: dict[str, list[dict[str, Any]]] = {}
    quality: dict[str, dict[str, Any]] = {}
    broker_timezones = set()
    for timeframe, imported in imports_by_timeframe.items():
        if not isinstance(timeframe, str) or not timeframe.strip():
            raise MarketDataBundleError("Timeframe names must be non-empty strings.")
        interval = timeframe_seconds[timeframe]
        if type(interval) is not int or interval <= 0:
            raise MarketDataBundleError(f"{timeframe}: interval must be a positive integer.")
        if not isinstance(imported, Mapping):
            raise MarketDataBundleError(f"{timeframe}: import payload must be an object.")
        candles = _validate_utc_candles(timeframe, imported)
        try:
            audit = audit_candle_series(candles, expected_interval_seconds=interval)
        except MarketDataImportError as exc:
            raise MarketDataBundleError(f"{timeframe}: {exc}") from exc
        candles_by_timeframe[timeframe] = candles
        quality[timeframe] = {
            "candle_count": len(candles),
            "gap_count": audit["gap_count"],
            "estimated_missing_intervals": audit["estimated_missing_intervals"],
            "gaps": audit["gaps"],
            "synthetic_bars_created": 0,
        }
        broker_timezones.add(imported.get("broker_timezone"))

    if len(broker_timezones) > 1:
        raise MarketDataBundleError(
            "Timeframes declare different broker timezones; verify feed/session provenance "
            "before combining them."
        )
    return {
        "schema_version": "market_data_bundle_v1",
        "symbol": symbol.strip().upper(),
        "source_id": source_id.strip(),
        "timestamp_basis": "UTC",
        "broker_timezone": next(iter(broker_timezones)),
        "timeframe_seconds": dict(timeframe_seconds),
        "candles_by_timeframe": candles_by_timeframe,
        "data_quality": quality,
        "limitations": [
            "Symbol and source identity are caller-supplied and are not proven by CSV contents.",
            (
                "Matching timezone labels do not prove that exports use the same broker "
                "feed or price basis."
            ),
            "Gap reports may include market closures; no candles are synthesized.",
            "Broker DST/session conventions and candle timestamp semantics require verification.",
        ],
    }
