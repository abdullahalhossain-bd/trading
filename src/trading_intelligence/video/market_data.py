"""Provider contract for historical candles; exchange/symbol mapping stays explicit."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol


class HistoricalCandleProvider(Protocol):
    """Implement this adapter for the selected broker/exchange/data vendor."""

    def fetch_candles(
        self,
        *,
        symbol: str,
        start_utc: datetime,
        end_utc: datetime,
        timeframe: str,
    ) -> list[dict[str, Any]]:
        """Return candles with ISO-8601 timezone-aware open_time and OHLCV fields."""
