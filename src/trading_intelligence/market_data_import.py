"""Import broker/MT5 OHLC CSV exports into normalized UTC candle records."""
from __future__ import annotations

import csv
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class MarketDataImportError(ValueError):
    """Raised when a broker CSV cannot be safely normalized."""


_ALIASES = {
    "timestamp": {"timestamp", "datetime", "date_time"},
    "date": {"date"},
    "time": {"time"},
    "open": {"open", "o"},
    "high": {"high", "h"},
    "low": {"low", "l"},
    "close": {"close", "c"},
    "volume": {"volume", "tickvol", "tick_volume", "vol"},
    "spread": {"spread"},
}


def _header(value: str) -> str:
    return value.strip().strip("<>").strip().lower().replace(" ", "_").replace("-", "_")


def _parse_datetime(value: str, fmt: str | None, timezone: ZoneInfo) -> datetime:
    try:
        parsed = datetime.strptime(value, fmt) if fmt else datetime.fromisoformat(value)
    except ValueError as exc:
        raise MarketDataImportError(f"Invalid candle datetime: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone)
    return parsed.astimezone(UTC)


def import_mt5_ohlc_csv(
    path: str | Path,
    *,
    broker_timezone: str,
    datetime_format: str | None = None,
    delimiter: str | None = None,
    timestamp_column: str | None = None,
) -> dict[str, Any]:
    """Read MT5 tab/comma CSV; require the broker timezone for naive timestamps.

    Supports a combined timestamp column or MT5's separate DATE/TIME columns.
    Prices are preserved as floats; timestamps become timezone-aware UTC ISO-8601.
    """
    try:
        timezone = ZoneInfo(broker_timezone)
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise MarketDataImportError("broker_timezone must be a valid IANA timezone.") from exc
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            chosen_delimiter = delimiter or (
                "\t" if sample.count("\t") > sample.count(",") else ","
            )
            reader = csv.DictReader(handle, delimiter=chosen_delimiter)
            if not reader.fieldnames:
                raise MarketDataImportError("CSV header row is missing.")
            columns = {_header(name): name for name in reader.fieldnames if name}

            def find_column(field: str) -> str | None:
                explicit = timestamp_column if field == "timestamp" else None
                if explicit:
                    if explicit not in reader.fieldnames:
                        raise MarketDataImportError(
                            f"Configured timestamp column {explicit!r} not found."
                        )
                    return explicit
                return next(
                    (
                        original
                        for normalized, original in columns.items()
                        if normalized in _ALIASES[field]
                    ),
                    None,
                )

            timestamp_col = find_column("timestamp")
            date_col = find_column("date")
            time_col = find_column("time") if timestamp_col is None else None
            if timestamp_col is None and (date_col is None or time_col is None):
                raise MarketDataImportError(
                    "CSV needs a timestamp column or separate DATE and TIME columns."
                )
            price_cols = {
                field: find_column(field) for field in ("open", "high", "low", "close")
            }
            missing = [field for field, column in price_cols.items() if column is None]
            if missing:
                raise MarketDataImportError(f"Missing OHLC columns: {', '.join(missing)}.")
            candles = []
            previous = None
            for row_number, row in enumerate(reader, start=2):
                try:
                    raw_timestamp = (
                        row[timestamp_col].strip()
                        if timestamp_col is not None
                        else f"{row[date_col].strip()} {row[time_col].strip()}"
                    )
                    stamp = _parse_datetime(raw_timestamp, datetime_format, timezone)
                    values = {
                        field: float(row[column].replace(",", "").strip())
                        for field, column in price_cols.items()
                    }
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    raise MarketDataImportError(
                        f"Invalid data at CSV row {row_number}."
                    ) from exc
                if any(not isfinite(value) for value in values.values()):
                    raise MarketDataImportError(f"Non-finite OHLC at CSV row {row_number}.")
                if values["high"] < max(values["open"], values["close"], values["low"]):
                    raise MarketDataImportError(f"Inconsistent high at CSV row {row_number}.")
                if values["low"] > min(values["open"], values["close"], values["high"]):
                    raise MarketDataImportError(f"Inconsistent low at CSV row {row_number}.")
                if previous is not None and stamp <= previous:
                    raise MarketDataImportError(
                        "CSV timestamps must be strictly increasing and unique."
                    )
                previous = stamp
                candle = {"timestamp": stamp.isoformat().replace("+00:00", "Z"), **values}
                for field in ("volume", "spread"):
                    column = find_column(field)
                    if column and row.get(column, "").strip():
                        try:
                            extra_value = float(row[column].replace(",", "").strip())
                        except ValueError as exc:
                            raise MarketDataImportError(
                                f"Invalid {field} at CSV row {row_number}."
                            ) from exc
                        if not isfinite(extra_value):
                            raise MarketDataImportError(
                                f"Non-finite {field} at CSV row {row_number}."
                            )
                        candle[field] = extra_value
                candles.append(candle)
    except OSError as exc:
        raise MarketDataImportError(f"Unable to read market data CSV: {source}") from exc
    if len(candles) < 2:
        raise MarketDataImportError("At least two valid OHLC rows are required.")
    return {
        "schema_version": "broker_ohlc_v1",
        "source_file": source.name,
        "broker_timezone": broker_timezone,
        "timestamp_basis": "broker_localized_then_utc",
        "candle_count": len(candles),
        "candles": candles,
        "limitations": [
            (
                "This imports exported OHLC bars; it does not connect to or verify a live "
                "MT5 terminal."
            ),
            "Broker timezone/DST conventions must be independently confirmed.",
            (
                "Tick-level execution, spread history and missing-bar completeness "
                "require separate validation."
            ),
        ],
    }



def audit_candle_series(
    candles: list[dict[str, Any]],
    *,
    expected_interval_seconds: int,
) -> dict[str, Any]:
    """Report timestamp gaps without fabricating bars or assuming market sessions."""
    if type(expected_interval_seconds) is not int or expected_interval_seconds <= 0:
        raise MarketDataImportError("expected_interval_seconds must be a positive integer.")
    if not isinstance(candles, list) or len(candles) < 2:
        raise MarketDataImportError("At least two candles are required for a gap audit.")
    timestamps = []
    for index, candle in enumerate(candles):
        if not isinstance(candle, dict):
            raise MarketDataImportError(f"candles[{index}] must be an object.")
        value = candle.get("timestamp")
        if not isinstance(value, str):
            raise MarketDataImportError(f"candles[{index}].timestamp must be ISO-8601.")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise MarketDataImportError(
                f"candles[{index}].timestamp must be ISO-8601."
            ) from exc
        if parsed.tzinfo is None:
            raise MarketDataImportError(
                f"candles[{index}].timestamp must include a timezone."
            )
        timestamps.append(parsed.astimezone(UTC))
    gaps = []
    intervals = zip(timestamps, timestamps[1:], strict=False)
    for index, (previous, current) in enumerate(intervals, start=1):
        elapsed = int((current - previous).total_seconds())
        if elapsed <= 0:
            raise MarketDataImportError("Candle timestamps must be strictly increasing and unique.")
        if elapsed > expected_interval_seconds:
            missing_estimate = max(0, round(elapsed / expected_interval_seconds) - 1)
            gaps.append(
                {
                    "after_candle_index": index - 1,
                    "before_candle_index": index,
                    "previous_timestamp": previous.isoformat(),
                    "next_timestamp": current.isoformat(),
                    "elapsed_seconds": elapsed,
                    "estimated_missing_intervals": missing_estimate,
                    "gap_classification": (
                        "multiple_interval_gap"
                        if elapsed > expected_interval_seconds * 1.5
                        else "extended_interval"
                    ),
                }
            )
    return {
        "schema_version": "ohlc_completeness_audit_v1",
        "candle_count": len(candles),
        "expected_interval_seconds": expected_interval_seconds,
        "gap_count": len(gaps),
        "estimated_missing_intervals": sum(
            item["estimated_missing_intervals"] for item in gaps
        ),
        "gaps": gaps,
        "synthetic_bars_created": 0,
        "limitations": [
            "Gaps can represent market closures, holidays, illiquidity or missing export data.",
            "The report does not distinguish expected session closures from missing broker data.",
            "No candles are synthesized or interpolated.",
        ],
    }
