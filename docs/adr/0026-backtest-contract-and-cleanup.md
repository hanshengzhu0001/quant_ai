# ADR-0026: Backtest checks before further inference or training

- Date: 2026-11-05
- Status: Fixed-window regression gate implemented; stateful portfolio engine pending

After Penn VPN was reconnected, the requested Claude Code command in `spacebar-dev`
returned `4` with exit status 0. Claude Code remains 2.1.268 and the existing saved
credential/configuration are unchanged. The unknown-model catalog warning does
not establish an authentication failure or an actual context-window capacity.

Existing local edits repair ECE boundary duplication, exact asset/benchmark date
alignment, and the initial-equity baseline for buy-and-hold drawdown. Preserve
these edits and verify them against hand-calculated regression cases, rather
than inferring correctness from the old test suite. Also verify next-open timing,
seven-session exits, signed exposure, costs, duplicate-session rejection and
future-data invariance of past features. Tests are synthetic, not profit evidence.

`window-accounting-v2` results use new evaluation filenames and input hashes.
Identical inputs reuse the evaluation without a second download. Changed inputs
require a new output path; old evaluation files remain untouched. Protocol reports
read the corrected version, enforce explicit date exclusions, and keep providers
separate. Recomputing old reports is a diagnostic reevaluation, not a fresh test.

Notebook 25 runs the offline contract tests and records source hashes and results.
Its explicit `portfolio_backtest_ready=False` remains until cash, holdings, daily
equity, execution/sizing policy, corporate actions and costs are implemented and
checked. Dollar/stock quantity recommendations require that portfolio layer.

## Research priority

1. Pass offline fixed-window checks.
2. Implement a bounded portfolio ledger and retain/fingerprint market snapshots.
3. Rescore existing predictions with matched deterministic baselines.
4. Compare single-agent GLM and multi-agent GLM with frozen inputs and rules.
5. Revisit SFT only after evidence of useful signal; reuse of validation is development.

## Recoverable local cleanup

Completed notebooks 18–24 moved intact to `notebooks/archive/training_diagnostics/`.
Their saved cell outputs are retained. `output.png` and `trainloss_valloss.png`
moved to `artifacts/research_figures/`. Existing root `.DS_Store`, pytest and Ruff
caches moved to `artifacts/cleanup_archive/2026-11-05/`. All these moves are reversible.
The paper PDF, source, configs, datasets, models and existing artifacts remain.
No Google Drive files were cleaned or deleted; Drive model/data dependencies need
a separate inventory before any cleanup there.
