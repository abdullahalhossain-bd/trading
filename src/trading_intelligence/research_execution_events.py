"""Nautilus-inspired deterministic order-event replay for offline research only.

This is a small event-sourced projection, not an exchange adapter or execution
engine. Persist the input events externally if durable audit/recovery is needed.
"""
from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any


class ResearchExecutionError(ValueError):
    """Invalid or out-of-order research execution event."""


TERMINAL_STATUSES = {"filled", "canceled", "rejected"}


def _timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ResearchExecutionError(f"{field} must be an ISO-8601 timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ResearchExecutionError(f"{field} must be ISO-8601.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ResearchExecutionError(f"{field} must include a timezone.")
    return parsed.astimezone(UTC)


def _decimal(value: Any, field: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ResearchExecutionError(f"{field} must be a finite decimal.")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ResearchExecutionError(f"{field} must be a finite decimal.") from exc
    if not result.is_finite() or (positive and result <= 0):
        raise ResearchExecutionError(f"{field} must be finite and positive.")
    return result


def replay_research_execution_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay a deterministic order-event stream into order/exposure projections.

    Event types:
      ORDER_SUBMITTED: order_id, instrument_id, side, quantity
      ORDER_ACCEPTED / ORDER_REJECTED / ORDER_CANCELED
      ORDER_PARTIALLY_FILLED / ORDER_FILLED: trade_id, fill_quantity, fill_price

    Duplicate event IDs with identical payloads are idempotently ignored.
    A repeated event ID with changed content, duplicate trade ID, invalid
    transition, overfill, or per-order time regression fails closed.
    """
    if not isinstance(events, list):
        raise ResearchExecutionError("events must be a list.")

    orders: dict[str, dict[str, Any]] = {}
    event_ids: dict[str, dict[str, Any]] = {}
    trade_ids: set[str] = set()
    timeline: list[dict[str, Any]] = []
    exposure: dict[str, Decimal] = {}
    duplicates_ignored = 0

    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ResearchExecutionError(f"events[{index}] must be an object.")
        event_id = event.get("event_id")
        order_id = event.get("order_id")
        kind = event.get("event_type")
        if not isinstance(event_id, str) or not event_id.strip():
            raise ResearchExecutionError(f"events[{index}].event_id is required.")
        if not isinstance(order_id, str) or not order_id.strip():
            raise ResearchExecutionError(f"events[{index}].order_id is required.")
        if not isinstance(kind, str):
            raise ResearchExecutionError(f"events[{index}].event_type is required.")
        kind = kind.upper()
        stamp = _timestamp(event.get("timestamp"), f"events[{index}].timestamp")

        if event_id in event_ids:
            if event_ids[event_id] != event:
                raise ResearchExecutionError(f"Conflicting duplicate event_id: {event_id}")
            duplicates_ignored += 1
            continue

        if kind == "ORDER_SUBMITTED":
            if order_id in orders:
                raise ResearchExecutionError(f"Order already exists: {order_id}")
            instrument = event.get("instrument_id")
            side = event.get("side")
            if not isinstance(instrument, str) or not instrument.strip():
                raise ResearchExecutionError("instrument_id is required.")
            if side not in {"BUY", "SELL"}:
                raise ResearchExecutionError("side must be BUY or SELL.")
            quantity = _decimal(event.get("quantity"), "quantity", positive=True)
            orders[order_id] = {
                "order_id": order_id,
                "instrument_id": instrument,
                "side": side,
                "order_quantity": quantity,
                "filled_quantity": Decimal("0"),
                "average_fill_price": None,
                "status": "submitted",
                "last_event_timestamp": stamp,
                "fill_count": 0,
                "reason": None,
            }
        else:
            if order_id not in orders:
                raise ResearchExecutionError(f"Event references unknown order: {order_id}")
            order = orders[order_id]
            if stamp < order["last_event_timestamp"]:
                raise ResearchExecutionError(f"Event time moved backwards for order {order_id}.")
            status = order["status"]
            if status in TERMINAL_STATUSES:
                raise ResearchExecutionError(
                    f"Cannot apply {kind} to terminal order {order_id} ({status})."
                )

            if kind == "ORDER_ACCEPTED":
                if status != "submitted":
                    raise ResearchExecutionError("ORDER_ACCEPTED requires submitted status.")
                order["status"] = "accepted"
            elif kind == "ORDER_REJECTED":
                if status != "submitted":
                    raise ResearchExecutionError("ORDER_REJECTED requires submitted status.")
                order["status"] = "rejected"
                order["reason"] = str(event.get("reason") or "venue_rejected")
            elif kind == "ORDER_CANCELED":
                if status not in {"accepted", "partially_filled"}:
                    raise ResearchExecutionError("ORDER_CANCELED requires an accepted order.")
                order["status"] = "canceled"
                order["reason"] = str(event.get("reason") or "canceled")
            elif kind in {"ORDER_PARTIALLY_FILLED", "ORDER_FILLED"}:
                if status not in {"accepted", "partially_filled"}:
                    raise ResearchExecutionError("A fill requires an accepted order.")
                trade_id = event.get("trade_id")
                if not isinstance(trade_id, str) or not trade_id.strip():
                    raise ResearchExecutionError("trade_id is required for fill events.")
                if trade_id in trade_ids:
                    raise ResearchExecutionError(f"Duplicate trade_id: {trade_id}")
                fill_quantity = _decimal(
                    event.get("fill_quantity"), "fill_quantity", positive=True
                )
                fill_price = _decimal(event.get("fill_price"), "fill_price", positive=True)
                remaining = order["order_quantity"] - order["filled_quantity"]
                if fill_quantity > remaining:
                    raise ResearchExecutionError(f"Order overfill detected: {order_id}")
                if kind == "ORDER_PARTIALLY_FILLED" and fill_quantity >= remaining:
                    raise ResearchExecutionError(
                        "ORDER_PARTIALLY_FILLED must leave positive quantity remaining."
                    )
                if kind == "ORDER_FILLED" and fill_quantity != remaining:
                    raise ResearchExecutionError(
                        "ORDER_FILLED quantity must complete the remaining order quantity."
                    )
                previous_notional = (
                    order["average_fill_price"] * order["filled_quantity"]
                    if order["average_fill_price"] is not None else Decimal("0")
                )
                new_filled = order["filled_quantity"] + fill_quantity
                order["average_fill_price"] = (
                    previous_notional + fill_price * fill_quantity
                ) / new_filled
                order["filled_quantity"] = new_filled
                order["fill_count"] += 1
                order["status"] = (
                    "filled" if kind == "ORDER_FILLED" else "partially_filled"
                )
                trade_ids.add(trade_id)
                signed = fill_quantity if order["side"] == "BUY" else -fill_quantity
                instrument = order["instrument_id"]
                exposure[instrument] = exposure.get(instrument, Decimal("0")) + signed
            else:
                raise ResearchExecutionError(f"Unsupported event_type: {kind}")

            order["last_event_timestamp"] = stamp

        event_ids[event_id] = event
        timeline.append({
            "sequence": len(timeline) + 1,
            "event_id": event_id,
            "order_id": order_id,
            "event_type": kind,
            "timestamp": stamp.isoformat(),
            "status_after_event": orders[order_id]["status"],
        })

    serialized_orders = []
    for order in orders.values():
        serialized_orders.append({
            **order,
            "order_quantity": str(order["order_quantity"]),
            "filled_quantity": str(order["filled_quantity"]),
            "remaining_quantity": str(order["order_quantity"] - order["filled_quantity"]),
            "average_fill_price": (
                str(order["average_fill_price"])
                if order["average_fill_price"] is not None else None
            ),
            "last_event_timestamp": order["last_event_timestamp"].isoformat(),
        })
    return {
        "schema_version": "research_execution_event_replay_v1",
        "status": "research_only",
        "event_count": len(timeline),
        "duplicate_event_count_ignored": duplicates_ignored,
        "orders": serialized_orders,
        "event_timeline": timeline,
        "net_filled_quantity_by_instrument": {
            instrument: str(quantity) for instrument, quantity in sorted(exposure.items())
        },
        "safety": {
            "broker_connected": False,
            "orders_submitted_to_broker": False,
            "live_execution_enabled": False,
            "paper_execution_enabled": False,
        },
        "limitations": [
            "This is an in-memory research projection, not a durable event store.",
            "Net filled quantity is not a broker-confirmed position or margin calculation.",
            "Late fills after terminal states require a dedicated reconciliation workflow.",
            (
                "No tick matching, partial-fill liquidity model, fees, "
                "swap or contract rules are applied."
            ),
            "Persist raw events before relying on replay for crash recovery.",
        ],
    }
