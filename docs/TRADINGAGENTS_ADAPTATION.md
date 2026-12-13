# TradingAgents concepts adapted for this platform

This implementation is an independent, narrow adaptation of architectural ideas
from [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents),
which is distributed under Apache-2.0. It does not vendor their source files.

## Adapted concepts

- Separate specialist roles instead of asking one model to make every judgment.
- Keep opposing Bull and Bear theses visible to a neutral research manager.
- Preserve evidence provenance, timestamps, and counter-evidence.
- Separate research conclusions from an independent risk gate.
- Treat quantitative risk statistics as historical measurements, not forecasts.

## Platform-specific safeguards

The first implementation is deterministic and evidence-driven, not an LLM debate.
It only scores evidence explicitly marked `verified`; unverified video observations
and conflicting observations remain visible but cannot create a directional edge.
Upstream validators must establish whether an item is verified and supply its
confidence score. This module does not verify MT5 timestamps by itself.

The research gate can promote a proposal only to shadow-backtest review after
independent checks for MT5 time, spread, margin, minimum lot feasibility, and
verified shadow-backtest status. The existing execution gate remains fail-closed.
No component added here can place a broker order or enable live execution.

## Next integration boundary

An upstream evidence adapter should map verified market-structure, candle, liquidity,
and broker-candle observations into `MarketEvidence`. A later LLM adapter may write
arguments around those evidence IDs, but must not add unsupported facts; the
deterministic evidence validator and independent risk gate must remain authoritative.
