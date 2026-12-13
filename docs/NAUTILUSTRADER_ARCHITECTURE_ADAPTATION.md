# NautilusTrader-inspired execution architecture

This project adopts selected architecture ideas from NautilusTrader without
copying its engine or enabling broker execution.

## Added research-only event replay

Module: \`trading_intelligence.research_execution_events\`

The event projection accepts an ordered stream of:
- \`ORDER_SUBMITTED\`
- \`ORDER_ACCEPTED\`
- \`ORDER_REJECTED\`
- \`ORDER_PARTIALLY_FILLED\`
- \`ORDER_FILLED\`
- \`ORDER_CANCELED\`

It maintains order lifecycle state, cumulative filled quantity, weighted
average fill price, per-instrument net filled quantity, and an auditable
event timeline. It uses Decimal arithmetic for quantity and price.

Safety properties:
- Identical duplicate event IDs are ignored; conflicting duplicates fail.
- Duplicate trade IDs, overfills, invalid state transitions, and per-order
  timestamp regressions fail closed.
- Partial fills may be followed by cancellation; filled quantity is retained.
- No MT5 order_send call, broker adapter, live execution, or paper execution
  is included. Existing RiskGate remains fail-closed.

## Concepts adapted

1. Event-driven state transitions: state changes are derived from explicit events.
2. Event-sourced projection: replay reconstructs order state from ordered history.
3. Explicit order lifecycle: submitted, accepted, partially filled, terminal.
4. Ports-and-adapters boundary: broker reports should be translated to internal
   events by a separate adapter, not mixed into strategy logic.
5. Reconciliation boundary: real broker order/position reports must be treated
   as authoritative evidence only when the broker report is explicit and complete.
   Missing position reports must never be interpreted as a flat account.

## Important limitations

This is an in-memory research projection, not a durable event store. Persist
raw events and add a separately reviewed reconciliation service before any
sandbox or live integration. A net filled quantity is not a broker position,
margin estimate, or proof that an order exists at the venue.

## Upstream references

- https://github.com/nautechsystems/nautilus_trader
- https://nautilustrader.io/docs/latest/concepts/events/
- https://nautilustrader.io/docs/latest/concepts/orders/
- https://nautilustrader.io/docs/latest/concepts/event_sourcing/
- https://nautilustrader.io/docs/latest/concepts/execution/reconciliation/

This is an independent, minimal implementation. No NautilusTrader source files
or implementation code are copied.
