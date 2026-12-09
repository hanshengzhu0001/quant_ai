# ADR 0028 — Fixed seven-session execution and isolated environment

Accepted 2026-11-05. Preserve continuous execution as a distinct policy.

The completed notebook 26 showed correct accounting and 23 passing tests, but
Anaconda's optional numexpr/bottleneck extensions emitted NumPy ABI errors.
Use a separate `.venv-backtest` with recorded dependency versions. Notebook
subprocesses prefer it and import preflight rejects stderr as well as failures.
No kernel restart or modification to the global Anaconda packages is needed.

`fixed_7d`: enter next supplied session open; liquidate at session seven close,
counting entry as day one. The close exit is pre-scheduled, not based on observing
that closing price. Closing fills have the same configurable fees/slippage as
opening fills; actual auction liquidity remains outside this simulator.

Every selected signal reserves a seven-session window independent of its action.
BUY invests the fixed fraction; HOLD and SELL remain cash (no shorting). Signals
whose execution falls within a reserved window are skipped, including the exit-day
open. A decision at exit-day close can enter the following open. Identical windows
are used by all baselines. Always-buy-seven-day replaces continuous buy-and-hold
in this mode. The two policy results must not be pooled.

Incomplete tail windows are not entered and are explicitly pending. This complete-
window retrospective policy depends on snapshot end; reports must disclose the
evaluation interval and tail exclusions. Daily marks still expose intra-holding
drawdown. Exchange-calendar completeness remains an input-validation responsibility.

Version is daily-long-only-v2. New reports use exclusive directories; previous
reports and the executed notebook backup remain untouched. No new inference,
training, or claim of predictive performance follows from these tests.
