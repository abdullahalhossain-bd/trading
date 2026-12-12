from types import SimpleNamespace

import pytest

from trading_intelligence.market_data.symbol_discovery import discover_symbols


class FakeMT5:
    def __init__(self, rows):
        self.rows = rows
        self.group = None

    def symbols_get(self, *, group):
        self.group = group
        return self.rows

    def last_error(self):
        return (0, "ok")


def test_symbol_discovery_returns_exact_exness_names_and_contract_metadata():
    mt5 = FakeMT5(
        [
            SimpleNamespace(
                name="XAUUSDm",
                description="Gold vs US Dollar",
                path="Metals\\Gold",
                currency_base="XAU",
                currency_profit="USD",
                digits=2,
                point=0.01,
                trade_mode=4,
                visible=True,
                trade_contract_size=100.0,
                volume_min=0.01,
                volume_max=200.0,
                volume_step=0.01,
            ),
            SimpleNamespace(
                name="XAUUSD",
                description="Gold vs US Dollar",
                path="Metals\\Gold",
                currency_base="XAU",
                currency_profit="USD",
                digits=2,
                point=0.01,
                trade_mode=4,
                visible=False,
                trade_contract_size=100.0,
                volume_min=0.01,
                volume_max=200.0,
                volume_step=0.01,
            ),
            SimpleNamespace(name="BTCUSDm", description="Bitcoin"),
        ]
    )

    result = discover_symbols(mt5, "xauusd")

    assert mt5.group == "*XAUUSD*"
    assert [item["name"] for item in result] == ["XAUUSD", "XAUUSDm"]
    assert result[0]["visible"] is False
    assert result[0]["currency_base"] == "XAU"
    assert result[0]["trade_contract_size"] == 100.0


def test_symbol_discovery_rejects_empty_or_invalid_query_and_limit():
    mt5 = FakeMT5([])

    with pytest.raises(ValueError, match="query"):
        discover_symbols(mt5, "  ")
    with pytest.raises(ValueError, match="limit"):
        discover_symbols(mt5, "BTCUSD", limit=0)


def test_symbol_discovery_fails_closed_when_mt5_returns_none():
    mt5 = FakeMT5(None)

    with pytest.raises(RuntimeError, match="discovery failed"):
        discover_symbols(mt5, "BTCUSD")


def test_exness_symbol_search_route_returns_exact_names_and_closes_adapter(monkeypatch):
    from trading_intelligence.api import exness_market_data_routes as routes

    fake = FakeMT5(
        [
            SimpleNamespace(name="XAUUSDm", description="Gold", digits=2, point=0.01),
        ]
    )

    class FakeAdapter:
        closed = False
        _mt5 = fake

        def connect(self):
            return {"broker": "Exness-MT5Trial14"}

        def close(self):
            self.closed = True

    adapter = FakeAdapter()
    monkeypatch.setattr(routes, "MetaTrader5Adapter", lambda: adapter)

    result = routes.search_exness_symbols("XAUUSD")

    assert result["broker"] == "Exness-MT5Trial14"
    assert result["symbols"][0]["name"] == "XAUUSDm"
    assert result["read_only"] is True
    assert adapter.closed is True


def test_exness_symbol_search_refuses_non_exness_server(monkeypatch):
    from fastapi import HTTPException

    from trading_intelligence.api import exness_market_data_routes as routes

    class FakeAdapter:
        _mt5 = FakeMT5([])

        def connect(self):
            return {"broker": "OtherBroker-Live"}

        def close(self):
            pass

    monkeypatch.setattr(routes, "MetaTrader5Adapter", FakeAdapter)

    with pytest.raises(HTTPException) as exc_info:
        routes.search_exness_symbols("BTCUSD")

    assert exc_info.value.status_code == 409
