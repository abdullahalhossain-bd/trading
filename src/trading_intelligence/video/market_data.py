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


class MetaTrader5HistoricalCandleProvider:
    """Historical candle adapter backed by the project's existing MT5 integration."""

    def __init__(self, adapter: Any | None = None) -> None:
        from trading_intelligence.market_data.mt5 import MetaTrader5Adapter

        self._adapter = adapter or MetaTrader5Adapter()
        self._connected = False

    def fetch_candles(
        self,
        *,
        symbol: str,
        start_utc: datetime,
        end_utc: datetime,
        timeframe: str,
    ) -> list[dict[str, Any]]:
        if not self._connected:
            self._adapter.connect()
            self._connected = True
        rows = self._adapter.candles_range(
            symbol=symbol,
            timeframe=timeframe,
            start=start_utc,
            end=end_utc,
        )
        return [
            {
                **item,
                "open_time": item.get("timestamp"),
                "volume": item.get("real_volume", item.get("tick_volume", 0)),
            }
            for item in rows
        ]

    def close(self) -> None:
        if self._connected:
            self._adapter.close()
            self._connected = False
