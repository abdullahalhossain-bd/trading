from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from trading_intelligence.market_data.mt5 import (
    MetaTrader5Adapter,
    MetaTrader5UnavailableError,
)


class FakeMT5:
    TIMEFRAME_M5 = 5

    def __init__(self) -> None:
        self.closed = False
        self.selected = []

    def initialize(self, **kwargs):
        self.initialize_kwargs = kwargs
        return True

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=False)

    def account_info(self):
        return SimpleNamespace(server="Exness-Demo")

    def shutdown(self):
        self.closed = True

    def symbol_info(self, symbol):
        return SimpleNamespace(visible=True)

    def symbol_select(self, symbol, enabled):
        self.selected.append((symbol, enabled))
        return True

    def copy_rates_from_pos(self, symbol, timeframe, start_pos, count):
        assert start_pos == 1
        assert timeframe == self.TIMEFRAME_M5
        return [
            {
                "time": 1796803200,
                "open": 4200.0,
                "high": 4205.0,
                "low": 4198.0,
                "close": 4202.0,
                "tick_volume": 120,
                "spread": 15,
                "real_volume": 0,
            }
        ]

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(
            time_msc=1796803200123,
            bid=4201.0,
            ask=4201.2,
            last=4201.1,
            volume=2.0,
        )

    def last_error(self):
        return (0, "ok")


def test_mt5_adapter_uses_explicit_terminal_path_from_environment(monkeypatch) -> None:
    terminal_path = r"C:\\Program Files\\MetaTrader 5 EXNESS\\terminal64.exe"
    monkeypatch.setenv("MT5_TERMINAL_PATH", terminal_path)
    fake = FakeMT5()
    adapter = MetaTrader5Adapter.__new__(MetaTrader5Adapter)
    adapter._mt5 = fake
    adapter._connected = False

    connection = adapter.connect()

    assert connection["connected"] is True
    assert fake.initialize_kwargs == {"path": terminal_path}
    adapter.close()


def test_mt5_adapter_returns_normalized_closed_candles() -> None:
    fake = FakeMT5()
    adapter = MetaTrader5Adapter.__new__(MetaTrader5Adapter)
    adapter._mt5 = fake
    adapter._connected = False

    assert adapter.connect()["connected"] is True
    candles = adapter.candles("XAUUSD", "M5", 100)

    assert len(candles) == 1
    candle = candles[0]
    assert candle["symbol"] == "XAUUSD"
    assert candle["timeframe"] == "M5"
    assert candle["open"] == 4200.0
    assert candle["high"] == 4205.0
    assert candle["low"] == 4198.0
    assert candle["close"] == 4202.0
    assert candle["is_closed"] is True
    assert candle["source"] == "mt5"
    assert datetime.fromisoformat(candle["timestamp"]).tzinfo == UTC
    adapter.close()
    assert fake.closed is True


def test_mt5_adapter_returns_latest_bid_ask_tick() -> None:
    adapter = MetaTrader5Adapter.__new__(MetaTrader5Adapter)
    adapter._mt5 = FakeMT5()
    adapter._connected = True

    tick = adapter.latest_tick("BTCUSD")

    assert tick["bid"] == 4201.0
    assert tick["ask"] == 4201.2
    assert tick["symbol"] == "BTCUSD"
    assert tick["source"] == "mt5"


def test_mt5_adapter_rejects_unsupported_timeframe() -> None:
    adapter = MetaTrader5Adapter.__new__(MetaTrader5Adapter)
    adapter._mt5 = FakeMT5()
    adapter._connected = True

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        adapter.candles("XAUUSD", "Q1", 10)


def test_mt5_adapter_rejects_invalid_ohlc_rows() -> None:
    fake = FakeMT5()
    fake.copy_rates_from_pos = lambda *args: [
        {
            "time": 1796803200,
            "open": 4200.0,
            "high": 4190.0,
            "low": 4198.0,
            "close": 4202.0,
            "tick_volume": 1,
            "spread": 1,
            "real_volume": 0,
        }
    ]
    adapter = MetaTrader5Adapter.__new__(MetaTrader5Adapter)
    adapter._mt5 = fake
    adapter._connected = True

    assert adapter.candles("XAUUSD", "M5", 10) == []


def test_mt5_missing_package_has_actionable_error(monkeypatch) -> None:
    import builtins

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "MetaTrader5":
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(MetaTrader5UnavailableError, match="Install the optional"):
        MetaTrader5Adapter()



def test_configured_exness_demo_symbols_report_exact_suffix_names() -> None:
    class SymbolInfo:
        visible = True
        digits = 2
        point = 0.01
        description = "Gold"

    adapter = MetaTrader5Adapter.__new__(MetaTrader5Adapter)
    adapter._mt5 = FakeMT5()
    adapter._mt5.symbol_info = lambda symbol: (
        SymbolInfo() if symbol == "XAUUSDm" else None
    )

    symbols = adapter.configured_symbols()

    assert symbols[0]["symbol"] == "XAUUSDm"
    assert symbols[0]["available"] is True
    assert symbols[0]["digits"] == 2
    assert symbols[1]["symbol"] == "BTCUSDm"
    assert symbols[1]["available"] is False
