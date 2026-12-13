import pytest

from trading_intelligence.research_execution_events import (
    ResearchExecutionError,
    replay_research_execution_events,
)


def _events():
    return [
        {
            "event_id": "e1", "order_id": "o1", "event_type": "ORDER_SUBMITTED",
            "timestamp": "2026-01-01T00:00:00Z", "instrument_id": "BTCUSDm",
            "side": "BUY", "quantity": "0.10",
        },
        {
            "event_id": "e2", "order_id": "o1", "event_type": "ORDER_ACCEPTED",
            "timestamp": "2026-01-01T00:00:01Z",
        },
        {
            "event_id": "e3", "order_id": "o1", "event_type": "ORDER_PARTIALLY_FILLED",
            "timestamp": "2026-01-01T00:00:02Z", "trade_id": "t1",
            "fill_quantity": "0.04", "fill_price": "50000",
        },
        {
            "event_id": "e4", "order_id": "o1", "event_type": "ORDER_FILLED",
            "timestamp": "2026-01-01T00:00:03Z", "trade_id": "t2",
            "fill_quantity": "0.06", "fill_price": "50100",
        },
    ]


def test_replays_partial_and_full_fill_events_with_weighted_average():
    result = replay_research_execution_events(_events())
    order = result["orders"][0]
    assert order["status"] == "filled"
    assert order["filled_quantity"] == "0.10"
    assert order["remaining_quantity"] == "0.00"
    assert order["average_fill_price"] == "50060"
    assert result["net_filled_quantity_by_instrument"]["BTCUSDm"] == "0.10"
    assert result["safety"]["live_execution_enabled"] is False


def test_duplicate_identical_event_is_idempotently_ignored():
    events = _events()
    result = replay_research_execution_events(events + [events[-1]])
    assert result["event_count"] == 4
    assert result["duplicate_event_count_ignored"] == 1


def test_conflicting_duplicate_event_id_is_rejected():
    events = _events()
    changed = {**events[0], "quantity": "0.20"}
    with pytest.raises(ResearchExecutionError, match="Conflicting duplicate"):
        replay_research_execution_events(events + [changed])


def test_overfill_and_duplicate_trade_id_are_rejected():
    events = _events()[:3]
    events.append({
        "event_id": "e4", "order_id": "o1", "event_type": "ORDER_FILLED",
        "timestamp": "2026-01-01T00:00:03Z", "trade_id": "t1",
        "fill_quantity": "0.06", "fill_price": "50100",
    })
    with pytest.raises(ResearchExecutionError, match="Duplicate trade_id"):
        replay_research_execution_events(events)


def test_invalid_transition_and_time_regression_are_rejected():
    events = _events()[:1]
    events.append({
        "event_id": "e2", "order_id": "o1", "event_type": "ORDER_FILLED",
        "timestamp": "2025-12-31T23:59:59Z", "trade_id": "t1",
        "fill_quantity": "0.10", "fill_price": "50000",
    })
    with pytest.raises(ResearchExecutionError, match="moved backwards"):
        replay_research_execution_events(events)


def test_partial_fill_cannot_consume_entire_remaining_quantity():
    events = _events()[:2]
    events.append({
        "event_id": "e3", "order_id": "o1", "event_type": "ORDER_PARTIALLY_FILLED",
        "timestamp": "2026-01-01T00:00:02Z", "trade_id": "t1",
        "fill_quantity": "0.10", "fill_price": "50000",
    })
    with pytest.raises(ResearchExecutionError, match="leave positive quantity"):
        replay_research_execution_events(events)


def test_cancel_after_partial_fill_preserves_filled_quantity():
    events = _events()[:3]
    events.append({
        "event_id": "e4", "order_id": "o1", "event_type": "ORDER_CANCELED",
        "timestamp": "2026-01-01T00:00:03Z", "reason": "user_cancel",
    })
    result = replay_research_execution_events(events)
    assert result["orders"][0]["status"] == "canceled"
    assert result["orders"][0]["filled_quantity"] == "0.04"
