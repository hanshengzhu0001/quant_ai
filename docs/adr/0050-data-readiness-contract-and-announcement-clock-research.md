# ADR 0050: Source-level data completion contract and announcement-clock evidence

Status: implemented source/clock repair and offline audit; no new performance claim.

## Concrete repair and verification

The canonical v5 panel omitted `available_at` for all 91 new-company rows. Their source bundles retained the SEC availability timestamps. The panel builder now explicitly exports those timestamps. A separate, hashed repaired panel preserves every prior feature, target, prediction and original artifact; no model was retrained.

Run `PYTHONPATH=src .venv-backtest/bin/python scripts/audit_consensus_readiness.py --output <new-directory>` from the repository root. Output directories cannot be overwritten. The audit strictly joins sample IDs, rejects duplicates/population mismatches, checks announcement < decision < execution, rejects actuals available after decision and forecasts available at/after announcement, hashes original raw files, and verifies forecast operands actually occur in their referenced raw response. Comparable revenue sources are checked separately. This is integrity verification, not independent historical-version certification.

Executed report: `artifacts/event_consensus/readiness_contract_v2_20261109/report.json`; repaired `panel.csv` is alongside it. Results: 302 events, 295 full quarterly actuals, all 295 with earlier revenue/EPS snapshot histories and numerical revenue gaps; 451 unique raw-reference/hash pairs checked; zero findings. The seven nonfinal events remain missing actuals rather than borrowing later results. Their inferred-period forecast coverage is sensitivity-only, not silently promoted to primary coverage.

Extracted optional fields: 102 revenue guidance records, 5 annual actions, 18 capex guidance records. These counts do not mean every other event should contain the corresponding quantity. Absence remains missing: an explicit zero revision requires two comparable observations. Further expansion must distinguish no disclosure from failed extraction using cited source text; it cannot manufacture a complete rectangular matrix. `collection_queue` records unresolved provenance and intentionally nonfinal records, with automatic backfill disabled.

## Research changes the interpretation, not the outcomes

[Wu et al., Extracting the Structure of Press Releases for Predicting Earnings Announcement Returns](https://arxiv.org/abs/2509.24254), accepted at ICAIF, studies over 138,000 releases (2005–2023). The abstract reports predictive content for announcement-day returns, but also that prices reflect the content at market open. This does not establish tradable seven-day drift after an entire reaction session.

[Christensen, Timmermann and Veliyev, Warp speed price moves](https://arxiv.org/abs/2601.08962), linked to the Journal of Financial Economics article, reports announcement-induced price jumps and post-announcement strategy results consistent with efficient price formation after 2016. It does not prove every post-event predictor fails; it raises the burden of demonstrating an incremental effect at our actual execution clock.

The [Dolt maintainer interview](https://www.dolthub.com/blog/2024-09-27-dolt-post-no-preference/) establishes a community publication history and daily market-data updates, but does not establish earnings-feed provider definitions or certify every historical value. Dated rows remain uncertified. A current checksum proves preservation since retrieval, not knowledge at the historical date.

## Decision

Keep the seven-session target fixed for the current comparator. Do not optimize a new horizon on reused outcomes or present explanatory announcement returns as executable profit. Keep Ridge, training-median prior and the old forest as fixed comparisons. A future text experiment must predict residual returns after the market-reaction features, with source-time filtering and a frozen unseen cohort; announcement-text classification alone is insufficient. Do not resume SFT or spend LLM inference merely because coverage increased.

Remaining genuine data work: verified historical forecast versions/provider methodology; provider-compatible EPS actuals; source-reviewed guidance missingness; then independent company/event coverage. No institutional forecast archive or complete EPS-surprise series was obtained in this repair, and no accuracy/profit increase is claimed.

## Fixed baseline replay and recurrence prevention

Follow-up completed without model selection: `scripts/verify_fixed_signal_baseline.py`, contract in `src/quant_ai/fixed_signal_contract.py`. Exact feature allowlists retain all registered missingness indicators. The runner rejects duplicate/overlapping samples, unmatured training labels (strict seven-calendar-day purge), held-out issuers in training, future/missing market clocks, infinite inputs and changed hashed inputs/model artifacts. Evaluation targets are removed before fitting; evaluation labels are joined after a prediction seal. Missing feature values remain missing until training-only imputation. These are enforced checks, not a promise that every possible data error has been eliminated.

A second export omission was identified: 91 new-company `market_as_of` values were absent. Their dates were reconstructed by rerunning the original reaction/market calculations from hash-verified stock/SPY snapshots using the original adjusted-price convention; all existing market feature values matched. The issuer-transfer builder now exports both `market_as_of` and source `available_at`. Patched views do not overwrite original artifacts.

Canonical successful replay: `artifacts/event_consensus/fixed_signal_replay_v6_20261109/`. All 42 fold/arm predictions matched saved fixed models within 1e-10. Old population (80): base MAE 3.4760 pp, dated 3.5672 pp; increment +0.0912 pp, quarterly interval [−0.0404,+0.2341]. New population (91): base 3.2010 pp, dated 3.1894 pp; increment −0.0116 pp, interval [−0.1878,+0.1474]. Thus the dated-information increment remains unconfirmed. Retain the baseline, do not promote a subgroup, retrain SFT or claim independent confirmation. Failed development runs v1–v5 were stopped by guards and preserved; their errors were implementation/export issues, not selected model candidates.

Targeted regression suite: 20 tests passed, including deliberate future-market, boundary, feature, issuer and overlap failures. Existing pandas timezone-deprecation warnings remain unrelated to the checks.
