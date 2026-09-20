# ADR-0013: Quarterly evidence refresh and forward learning targets

- Status: Accepted
- Date: 2026-09-19

## Evidence diagnosis

The collector already selected a historical 10-Q. The compact extractor only used
the 10-K, discarding quarterly financial information. FY2024 annual facts continued
to dominate February 2025 inputs. Counts alone could not detect this omission.
The submissions cache also needed refreshing and historical submission shards
needed to be searched before selecting the latest filing.

## Decision

`compact-evidence-v3` extracts Apple quarterly inline XBRL from the hashed raw
filing. Fiscal year, quarter, context start/end dates, dimensions, units and scale
are read from the document. Only 70–105-day durations qualify; six/nine-month YTD
values cannot substitute for quarterly data. Conflicting values are omitted.
Services margin is derived from segment revenue minus segment cost when necessary.
An annual filing supersedes an older fiscal Q3; that older quarter is excluded from
compact facts so the model does not receive duplicated, stale period context.
This supersession correction is emitted as `compact-evidence-v3.1`; earlier v3
artifacts remain immutable diagnostics and are not silently reused.

SEC discovery combines recent submissions and historical shards, sorts by actual
acceptance timestamps, and excludes post-cutoff filings. It captures the most recent
Item 2.02 earnings 8-K and its linked EX-99 HTML exhibits. Discovery is snapshotted
per run; immutable filing payloads remain cached. Acceptance is a conservative
availability time, not a claim to the earliest newsroom publication time.

The new coverage gate blocks a latest quarterly report missing key metrics, missing
earnings exhibits/summaries, and incomplete filing discovery. When an earnings 8-K
postdates the latest structured financial filing, the date stays blocked until
structured exhibit extraction is supported or the new filing becomes available.
This deliberately exposes an unsupported interval rather than silently using the
old quarter. Captured summaries are not verified management guidance or analyst
consensus surprises; those remain missing data. Annual background facts remain
available alongside explicitly labelled quarterly facts.

January 30, 2025 at 16:00 ET must not receive that evening's earnings. The January
31 10-Q may be used only after its actual acceptance time. February dates should
contain FY2025 Q1 facts. Rebuilding fold 3 is a data diagnostic, not a new holdout.

## Learning targets

The uploaded Trading-R1 §3.5 describes forward returns, but Algorithm S1 displays
backward `shift(horizon)` returns. We explicitly choose a prospective adaptation:

- EMA span 3, pandas `adjust=True`;
- forward EMA returns over 3/7/15 observed trading sessions;
- normalization by trailing 20-session standard deviation of corresponding
  backward horizon returns, evaluated at the decision date (`ddof=1`);
- weights 0.3/0.5/0.2; five classes at 3/15/53/85 percentiles;
- per-ticker quantiles fitted only on training targets whose entire 15-session
  outcome is observable by a user-specified `train_end`, then frozen;
- boundary-crossing training dates purged, missing future tails unlabelled,
  zero-volatility/insufficient-history/degenerate distributions rejected.

Version `trading-r1-forward-v1` is a paper-inspired learning target, not an exact
reproduction and not a replacement for next-open execution or 7-day P&L. Target
artifacts are kept under `artifacts/labels`, outside the predictor's evidence
bundle. Raw CSV hashes and calibration provenance are saved. Historical adjusted
prices remain prototype data with corporate-action provenance limitations.

## Execution and next gates

Notebook 14 runs on CPU, contains credential entry and makes zero Gemini calls.
It rebuilds the known fold-3 evidence, then optionally creates a multi-ticker label
dataset. New timestamped paths preserve earlier evidence, decisions and scores.
Legacy v2 compacts can still be audited under their historical contract; newly
built compacts require the stronger gate. No protocol-v4 prompt or anchor changed.

Before more paid inference: inspect refreshed quarterly/source coverage, complete
the offline anchor comparison, and preregister an independent ablation with a
matched single-agent/no-anchor baseline. Do not promise that fresher inputs or
five-class targets improve returns. SFT/RL and guidance/surprise extraction remain
subsequent work, conditional on data audits and adequate training coverage.
