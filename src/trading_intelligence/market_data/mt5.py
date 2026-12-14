from __future__ import annotations

import os
from datetime import UTC, datetime
from math import isfinite
from typing import Any

EXNESS_DEMO_SYMBOLS: dict[str, str] = {"XAUUSD": "XAUUSDm", "BTCUSD": "BTCUSDm"}


TIMEFRAMES: dict[str, str] = {
    "M1": "TIMEFRAME_M1",
    "M2": "TIMEFRAME_M2",
    "M3": "TIMEFRAME_M3",
    "M4": "TIMEFRAME_M4",
    "M5": "TIMEFRAME_M5",
    "M6": "TIMEFRAME_M6",
    "M10": "TIMEFRAME_M10",
    "M12": "TIMEFRAME_M12",
    "M15": "TIMEFRAME_M15",
    "M20": "TIMEFRAME_M20",
    "M30": "TIMEFRAME_M30",
    "H1": "TIMEFRAME_H1",
    "H2": "TIMEFRAME_H2",
    "H3": "TIMEFRAME_H3",
    "H4": "TIMEFRAME_H4",
    "H6": "TIMEFRAME_H6",
    "H8": "TIMEFRAME_H8",
    "H12": "TIMEFRAME_H12",
    "D1": "TIMEFRAME_D1",
    "W1": "TIMEFRAME_W1",
    "MN1": "TIMEFRAME_MN1",
}


_TV_TO_MT5_TIMEFRAMES: dict[str, str] = {
    "1m": "M1", "1": "M1", "2m": "M2", "2": "M2", "3m": "M3", "3": "M3",
    "4m": "M4", "4": "M4", "5m": "M5", "5": "M5", "6m": "M6", "6": "M6",
    "10m": "M10", "10": "M10", "12m": "M12", "12": "M12", "15m": "M15", "15": "M15",
    "20m": "M20", "20": "M20", "30m": "M30", "30": "M30",
    "1h": "H1", "60": "H1", "60m": "H1",
    "2h": "H2", "120": "H2", "3h": "H3", "180": "H3",
    "4h": "H4", "240": "H4", "6h": "H6", "360": "H6",
    "8h": "H8", "480": "H8", "12h": "H12", "720": "H12",
    "1d": "D1", "d": "D1", "1w": "W1", "w": "W1", "mn": "MN1",
}


def _normalize_timeframe(timeframe: str) -> str:
    raw = timeframe.strip()
    if raw == "1M":
        return "MN1"
    upper = raw.upper()
    if upper in TIMEFRAMES:
        return upper
    return _TV_TO_MT5_TIMEFRAMES.get(raw.lower(), upper)


class MetaTrader5UnavailableError(RuntimeError):
    """Raised when the local MetaTrader 5 terminal or Python package is unavailable."""


class MetaTrader5Adapter:
    """Thin adapter over the user's already-installed and logged-in MT5 terminal.

    The MetaTrader5 Python package communicates with a local Windows terminal.
    It is intentionally imported lazily so the rest of the platform works on Linux.
    """

    def __init__(self) -> None:
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise MetaTrader5UnavailableError(
                "Install the optional MetaTrader5 package on Windows and open the MT5 terminal."
            ) from exc
        self._mt5 = mt5
        self._connected = False

    def connect(self) -> dict[str, Any]:
        try:
            from dotenv import load_dotenv
            load_dotenv(".env", override=False)
        except ImportError:
            pass
        terminal_path = os.getenv("MT5_TERMINAL_PATH")
        initialize_kwargs = {"path": terminal_path} if terminal_path else {}
        if not self._mt5.initialize(**initialize_kwargs):
            raise MetaTrader5UnavailableError(
                f"MT5 initialize failed (path={terminal_path or 'auto-discovery'}): "
                f"{self._mt5.last_error()}"
            )
        self._connected = True
        terminal = self._mt5.terminal_info()
        if terminal is None or not terminal.connected:
            self.close()
            raise MetaTrader5UnavailableError("MT5 terminal is not connected to its broker.")
        account = self._mt5.account_info()
        if account is None or not getattr(account, "server", None):
            self.close()
            raise MetaTrader5UnavailableError(
                "MT5 account information or broker server is unavailable."
            )
        return {
            "connected": True,
            "trade_allowed": bool(terminal.trade_allowed),
            "broker": str(account.server),
            "data_source": "MetaTrader5 terminal",
        }

    def close(self) -> None:
        if self._connected:
            self._mt5.shutdown()
            self._connected = False

    def configured_symbols(self) -> list[dict[str, Any]]:
        """Report exact Exness demo symbol availability from the connected terminal."""
        results = []
        for market, broker_symbol in EXNESS_DEMO_SYMBOLS.items():
            info = self._mt5.symbol_info(broker_symbol)
            results.append(
                {
                    "market": market,
                    "symbol": broker_symbol,
                    "available": info is not None,
                    "visible": bool(info.visible) if info is not None else False,
                    "digits": int(info.digits) if info is not None else None,
                    "point": float(info.point) if info is not None else None,
                    "description": str(info.description) if info is not None else None,
                }
            )
        return results

    def _select_symbol(self, symbol: str) -> None:
        if not symbol or len(symbol) > 64:
            raise ValueError("A valid broker symbol is required.")
        info = self._mt5.symbol_info(symbol)
        if info is None:
            raise ValueError(f"Unknown MT5 broker symbol: {symbol}")
        if not info.visible and not self._mt5.symbol_select(symbol, True):
            raise MetaTrader5UnavailableError(
                f"Could not enable symbol {symbol}: {self._mt5.last_error()}"
            )

    def candles(
        self, symbol: str, timeframe: str, count: int, *, include_current: bool = False
    ) -> list[dict[str, Any]]:
        self._select_symbol(symbol)
        timeframe_key = _normalize_timeframe(timeframe)
        constant_name = TIMEFRAMES.get(timeframe_key)
        if constant_name is None:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        mt5_timeframe = getattr(self._mt5, constant_name, None)
        if mt5_timeframe is None:
            raise MetaTrader5UnavailableError(
                f"The installed MT5 terminal does not expose timeframe {timeframe_key}."
            )
        start_pos = 0 if include_current else 1
        rates = self._mt5.copy_rates_from_pos(symbol, mt5_timeframe, start_pos, count)
        if rates is None:
            raise MetaTrader5UnavailableError(
                f"MT5 candle request failed: {self._mt5.last_error()}"
            )
        candles = []
        for row in rates:
            values = {key: float(row[key]) for key in ("open", "high", "low", "close")}
            if not all(isfinite(value) for value in values.values()):
                continue
            if values["high"] < max(values["open"], values["close"], values["low"]) or values[
                "low"
            ] > min(values["open"], values["close"], values["high"]):
                continue
            timestamp = datetime.fromtimestamp(int(row["time"]), tz=UTC)
            candles.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe_key,
                    "timestamp": timestamp.isoformat(),
                    **values,
                    "tick_volume": int(row["tick_volume"]),
                    "spread": int(row["spread"]),
                    "real_volume": int(row["real_volume"]),
                    "is_closed": not include_current,
                    "source": "mt5",
                }
            )
        return candles

    def candles_range(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[dict[str, Any]]:
        """Fetch closed candles in the half-open UTC interval [start, end)."""
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("Historical range start and end must be timezone-aware.")
        start_utc, end_utc = start.astimezone(UTC), end.astimezone(UTC)
        if start_utc >= end_utc:
            raise ValueError("Historical range start must be earlier than end.")
        self._select_symbol(symbol)
        timeframe_key = _normalize_timeframe(timeframe)
        constant_name = TIMEFRAMES.get(timeframe_key)
        if constant_name is None:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        mt5_timeframe = getattr(self._mt5, constant_name, None)
        if mt5_timeframe is None:
            raise MetaTrader5UnavailableError(
                f"The installed MT5 terminal does not expose timeframe {timeframe_key}."
            )
        rates = self._mt5.copy_rates_range(symbol, mt5_timeframe, start_utc, end_utc)
        if rates is None:
            raise MetaTrader5UnavailableError(
                f"MT5 historical candle request failed: {self._mt5.last_error()}"
            )
        candles = []
        for row in rates:
            timestamp = datetime.fromtimestamp(int(row["time"]), tz=UTC)
            if not start_utc <= timestamp < end_utc:
                continue
            values = {key: float(row[key]) for key in ("open", "high", "low", "close")}
            if not all(isfinite(value) for value in values.values()):
                continue
            if values["high"] < max(values["open"], values["close"], values["low"]) or values[
                "low"
            ] > min(values["open"], values["close"], values["high"]):
                continue
            candles.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe_key,
                    "timestamp": timestamp.isoformat(),
                    **values,
                    "tick_volume": int(row["tick_volume"]),
                    "spread": int(row["spread"]),
                    "real_volume": int(row["real_volume"]),
                    "is_closed": True,
                    "source": "mt5",
                }
            )
        return candles

    def latest_tick(self, symbol: str) -> dict[str, Any]:
        self._select_symbol(symbol)
        tick = self._mt5.symbol_info_tick(symbol)
        if tick is None:
            raise MetaTrader5UnavailableError(f"MT5 tick request failed: {self._mt5.last_error()}")
        timestamp_ms = int(tick.time_msc)
        bid, ask, last = float(tick.bid), float(tick.ask), float(tick.last)
        if not all(isfinite(value) for value in (bid, ask, last)):
            raise MetaTrader5UnavailableError("MT5 returned non-finite tick prices.")
        return {
            "symbol": symbol,
            "timestamp": datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC).isoformat(),
            "bid": bid,
            "ask": ask,
            "last": last,
            "volume": float(tick.volume),
            "source": "mt5",
        }

    def ticks(self, symbol: str, *, lookback_seconds: int = 120) -> list[dict[str, Any]]:
        """Fetch an overlapping recent tick window; persistence deduplicates replays."""
        from datetime import timedelta

        if not 1 <= lookback_seconds <= 3600:
            raise ValueError("lookback_seconds must be between 1 and 3600.")
        self._select_symbol(symbol)
        start = datetime.now(UTC) - timedelta(seconds=lookback_seconds)
        flag = getattr(self._mt5, "COPY_TICKS_ALL", None)
        if flag is None:
            raise MetaTrader5UnavailableError("MT5 COPY_TICKS_ALL flag is unavailable.")
        rows = self._mt5.copy_ticks_from(symbol, start, 10000, flag)
        if rows is None:
            raise MetaTrader5UnavailableError(
                f"MT5 tick history request failed: {self._mt5.last_error()}"
            )
        result = []
        for row in rows:
            timestamp_ms = int(row["time_msc"])
            bid, ask, last = (float(row[key]) for key in ("bid", "ask", "last"))
            volume = float(row["volume"])
            volume_real = float(row["volume_real"])
            if not all(isfinite(value) for value in (bid, ask, last, volume, volume_real)):
                continue
            if timestamp_ms <= 0 or volume < 0 or volume_real < 0:
                continue
            result.append(
                {
                    "symbol": symbol,
                    "timestamp_ms": timestamp_ms,
                    "timestamp": datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC).isoformat(),
                    "bid": bid,
                    "ask": ask,
                    "last": last,
                    "volume": volume,
                    "volume_real": volume_real,
                    "flags": int(row["flags"]),
                    "source": "mt5",
                }
            )
        return result
