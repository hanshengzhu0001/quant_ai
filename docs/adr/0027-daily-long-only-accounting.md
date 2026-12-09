# ADR 0027: Offline daily long-only accounting

Accepted 2026-11-05. Notebook 26 follows the passing window contract gate.

Use a single asset plus cash, fractional adjusted-price units, no leverage or
shorting. Close-time signals execute at the next supplied session open. BUY
targets 50% of pre-trade opening NAV, capped by cash including transaction costs;
SELL liquidates; HOLD keeps shares. Repeated BUY rebalances and may reduce an
existing position. No seven-day expiration or forced final liquidation. This is
a new continuous execution policy, not a replacement for seven-day label scoring.

Default costs: 5 bps per side, zero slippage; both configurable. Price gaps affect
fills. Costs and slippage reduce cash. Daily close NAV includes all open holdings;
drawdown starts at initial capital. Cash, momentum20, SMA50, and one-entry
fixed-fraction buy-and-hold use the same engine, schedule and assumptions.

The offline notebook first runs hand-calculated regression tests and a demo.
Actual replay requires explicit saved workflows, their hash-matched compacts,
one provider/model/protocol/ticker, and a frozen OHLC CSV. Signals on the final
session remain pending and are reported. Duplicate signals fail rather than
selecting a convenient result. Existing artifacts are untouched. New exclusive
run directories copy prices/signals and store hashes, code hash, source selection,
daily ledgers, trades and reports.

Limitations: caller must verify complete exchange calendar, timestamp accuracy
and consistent adjusted-price provenance. No corporate-action cash ledger,
intraday drawdown, broker integer shares, interest, taxes or multi-asset netting.
No assertion that an old prediction's evidence is semantically correct. Previously
inspected outcomes remain diagnostic. Actual strategy performance is unmeasured
until selected real inputs are replayed; unit tests establish accounting only.

Next: replay frozen real inputs, inspect trade reconciliations and cost sensitivity,
then compare equal-input provider/agent designs without tuning on replay outcomes.
