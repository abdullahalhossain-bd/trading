from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from trading_intelligence.market_data.mt5 import MetaTrader5Adapter


class FakeMT5:
    TIMEFRAME_M5 = 5

    def __init__(self, rows):
        self.rows = rows
        self.request = None

    def symbol_info(self, symbol):
        return SimpleNamespace(visible=True)

    def copy_rates_range(self, symbol, timeframe, start, end):
        self.request = (symbol, timeframe, start, end)
        return self.rows

    def last_error(self):
        return "fake error"


def _rate(timestamp: int, *, close: float = 10.5):
    return {
        "time": timestamp,
        "open": 10.0,
        "high": 11.0,
        "low": 9.0,
        "close": close,
        "tick_volume": 20,
        "spread": 2,
        "real_volume": 0,
    }


def test_candles_range_returns_closed_source_rows_in_half_open_range():
    start = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
    end = datetime(2026, 12, 8, 10, 10, tzinfo=UTC)
    adapter = object.__new__(MetaTrader5Adapter)
    adapter._mt5 = FakeMT5(
        [
            _rate(int(start.timestamp())),
            _rate(int(end.timestamp())),
        ]
    )

    candles = adapter.candles_range("XAUUSDm", "M5", start, end)

    assert len(candles) == 1
    assert candles[0]["timestamp"] == start.isoformat()
    assert candles[0]["is_closed"] is True
    assert adapter._mt5.request == ("XAUUSDm", 5, start, end)


def test_candles_range_requires_aware_ordered_dates():
    adapter = object.__new__(MetaTrader5Adapter)
    adapter._mt5 = FakeMT5([])
    start = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="timezone-aware"):
        adapter.candles_range("XAUUSDm", "M5", start.replace(tzinfo=None), start)

    with pytest.raises(ValueError, match="earlier"):
        adapter.candles_range("XAUUSDm", "M5", start, start)



def test_connect_uses_explicit_terminal_path_from_environment(monkeypatch):
    class ConnectFakeMT5:
        def __init__(self):
            self.initialize_kwargs = None

        def initialize(self, **kwargs):
            self.initialize_kwargs = kwargs
            return True

        def terminal_info(self):
            return SimpleNamespace(connected=True, trade_allowed=False)

    fake = ConnectFakeMT5()
    adapter = object.__new__(MetaTrader5Adapter)
    adapter._mt5 = fake
    adapter._connected = False
    monkeypatch.setenv(
        "MT5_TERMINAL_PATH",
        r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe",
    )

    result = adapter.connect()

    assert fake.initialize_kwargs == {
        "path": r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe"
    }
    assert result["connected"] is True
    assert result["trade_allowed"] is False
    assert adapter._connected is True
