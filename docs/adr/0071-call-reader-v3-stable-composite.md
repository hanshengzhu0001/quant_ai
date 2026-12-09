# ADR 0071 — Call reader v3: stable sub-score composite, fixed-slot book, Q4-2026 holdout

Status: registered 2026-12-08. Development used only 2026 reads through 2026-11-30. No Q4-2026 call had been fetched or read.

## Why

v2 failed the first look at Q3 (ADR 0070). Its rank IC was 0.004, and its book lost 5.8% after costs. The development work on all four 2026 seasons, with the same v2 reads and no new LLM calls, found three things:

1. **The headline probability is unstable.** By season, its IC was 0.037 (Jan–Mar), 0.124 (Apr–Jun), 0.032 (Jul–Sep) and 0.012 (Oct–Nov). Most of the ADR 0069 holdout result came from one season.
2. **Some sub-scores are stable.** `guidance_vs_expectations` was positive in every season (0.038–0.097), as was `margin_trend` (0.021–0.071).
3. **Costs came mainly from book construction, not from the signal.** Re-equal-weighting every day spread each new name across all positions. Q3 turnover was about 0.6 a day, roughly 1.3 pp of cost per 20-day cycle against a theoretical 0.4 pp.

## Development, and how the features were chosen

- **Rule:** keep a v2 sub-score if its within-week rank IC is positive in every development season, then weight the kept ones equally. A leave-one-season-out run selected the same four features in all four folds. The out-of-fold composite IC was 0.052, 0.105, 0.065 and 0.040, so the selection itself is stable.
- **Features:** `outperform_probability`, `guidance_vs_expectations`, `margin_trend`, `analyst_concern`. `demand_trend` and `management_candor` are dropped (they change sign across seasons). The day-0 reaction is not added (it also changes sign).
- **Gross tercile spread of the composite per 20 days:** 1.25, 2.30, 1.37 and 1.10 pp by season. The cost per 20-day cycle with fixed slots is about 0.40 pp.
- **Q3 book in development** (in-sample, and the hedge ratio was fitted on it): net +2.89% hedged and +0.42% unhedged, with costs of 1.03%. The v2 book's costs were 2.46%. These figures are a sanity check, not evidence.

## Frozen v3 specification

- **Reader:** the v2 prompt, model settings and parser, unchanged (`call-reader-v2` reads). If the course GLM version changes before the holdout is read, the holdout is void.
- **Score:** for each feature, the mid-rank of the read against the frozen distribution of 5,451 development reads, summed over the four features. Stored in `configs/call_reader_v3_reference.json`.
- **Sides:** long if the score is ≥ 2.3853; short if ≤ 1.6905. These are the terciles of development scores.
- **Book** (`book_fixed`): each new position takes 1/200 of capital in its leg at the close of d0 + 1. It drifts with no rebalancing and closes at the close of d0 + 21. Costs are 10 bp one-way at entry and exit, plus 1% a year borrow on short gross. A fixed SPY hedge of −0.42 × SPY applies on each day the book holds positions; the 0.42 is the beta of the Q3 development book, frozen.

## Registered holdout: the Q4-2026 season

- **Sample:** calls with reaction days 2027-01-04..2027-02-26, built by the same pipeline (`call_reader_v3 build`), then read once with one uniform retry and evaluated once (`call_reader_v3 evaluate --sample q4`). Evaluation is expected in early April 2027, after the last window closes and WRDS has the transcripts.
- **Condition 1, signal:** applied to the v3 composite. A within-week permutation test, one-sided, p < 0.05. The controlled t is ≥ 2 and positive. The controls are SUE and the reaction if I/B/E/S covers more than half the calls; otherwise the reaction alone, and that is disclosed.
- **Condition 2, book:** net cumulative return (hedged) > 0, and costs < half of gross.
- **Verdict:** pass only if both conditions hold. A pass permits a second registered season before any capital. A fail ends the earnings-call reader line, with no v4 tuned on Q4.
- **Power:** about 1,800 calls gives a minimum detectable IC of about 0.066. The development out-of-fold IC averages about 0.065, so the chance of detecting an edge of that size is only about 50–70%. A fail is therefore not proof of no edge, but it is the registered stop.

## Accepted limits

- The universe is frozen at the 2025-12 CRSP month and prices come from yfinance (no delisting returns). Both are as in ADR 0070.
- Choosing features by looking at four seasons is mild selection. The leave-one-season-out check limits it but does not remove it.
- One hedge ratio over a 20-session horizon cannot neutralize sector or factor exposure.

## Addendum, 2026-12-09: an earlier holdout on the second half of 2025

Registered before any second-half-2025 call was fetched for this purpose. The Q4-2026 holdout above stays registered as the final confirmation.

**Why this sample is available.** v3 development used only 2026 reads. The 2025 calls were never used to choose features, thresholds or the hedge. The one open question is model memory. Splitting the ADR 0069 memory reads by half-year gives a composite IC of 0.230 for 2024 H2 (148 calls), 0.005 for 2025 H1 (124) and 0.062 for 2025 H2 (127), against 0.040–0.105 for 2026 seasons. That points to memory concentrated before 2025, but at about 125 calls each the evidence is weak.

**Sample.** Calls with reaction days 2025-07-01..2025-11-28, built by the same pipeline (`call_reader_v3 build --sample h2_25`). It differs in three ways:

- **Universe:** membership at the prior month-end, not frozen at 2025-12.
- **Returns:** CRSP `dsf_v2` daily returns, which include delisting returns, with SPY at permno 84398, replacing yfinance. This avoids dropping firms delisted during the window.
- **Exclusions:** every call already read in any form is dropped. That covers the 400 ADR 0069 memory calls and all v1 reads.

**Test.** The conditions are unchanged from the holdout above: the reader, reference, thresholds, slots, costs, the 0.42 hedge, and conditions 1 and 2. I/B/E/S covers this period, so SUE and the reaction are both controls.

**Reading the result.**

- A fail ends the earnings-call line now. Memory could only have flattered the result, so a fail here is clean.
- A pass is weaker evidence than a clean post-horizon pass. It allows preparation of the paper book, but no capital before the Q4-2026 holdout also passes.
- If the composite IC exceeds 0.15, about twice the best 2026 season, memory is presumed and the sample is void.

## H2-2025 holdout result, 2026-12-09

**Verdict: FAIL. Condition 1 (signal) passes clearly; condition 2 (book) fails. Under the registered rule this ends the earnings-call reader line.**

The sample had 3,168 calls. After excluding calls already read, 2,947 were read (24 failed reads were retried once). 2,896 calls over 22 weeks were evaluated, with SUE and reaction both as controls.

| Condition 1: signal | H2-2025 |
|---|---|
| Rank IC (memory void above 0.15) | **0.064** |
| Minimum detectable IC | 0.052 |
| Permutation p, one-sided | **0.0002** |
| Controlled t (SUE + reaction) | **3.31** |
| Mean 20-day target by tercile: low / mid / high | 0.35 / 1.85 / 2.20 pp |

| Condition 2: book, 2025-07-07..12-30 (124 days) | Hedged (registered) | Unhedged | Hedged, d0 entry | Hedged, 20 bp |
|---|---|---|---|---|
| Gross cumulative | 3.77% | 3.77% | 7.86% | 3.77% |
| Costs | 2.45% | 2.45% | 2.44% | 4.47% |
| **Net cumulative** | **−3.14%** | +1.27% | +0.21% | −5.07% |
| Net Sharpe, annualized | −0.52 | 0.31 | 0.09 | −0.88 |
| Beta to SPY | −0.55 | −0.13 | −0.52 | −0.55 |

- **Condition 2 fails twice over.** The registered hedged book has a negative net return, and costs (2.45%) exceed half of gross (1.89%).

### Reading

- **The signal itself is real and out of sample.** The IC of 0.064 sits inside the range of the 2026 development seasons and well below the memory flag. Selection on 2026 carried over to an untouched period. That supports the sub-score composite as a measurement of something in the calls.
- **The book cannot harvest it.** Three things stand in the way:
  1. **The frozen 0.42 hedge was wrong for this period.** The unhedged book already had beta −0.13 (the short leg was larger: 0.86 vs 0.75 gross), so the hedge pushed beta to −0.55 in a rising market.
  2. **Much of the edge lands on the first day after the reaction day.** Entering at the d0 close doubles gross (7.86% vs 3.77%). Entering at d0 + 1 misses it, and entering at the d0 close needs a read before the close, which is not reliable for afternoon calls.
  3. **Costs take about 5% a year** against a gross spread that, at this size, is about the same.
- **Choosing the unhedged or d0 variant now would be selecting on the holdout.** Neither is a pass under the registration.

### Decision

- The call reader line stops here, as registered. The Q4-2026 holdout is cancelled: there is no live specification left for it to confirm.
- What stays as a finding is that an LLM-read composite of guidance, margin, outperformance and analyst concern carries an out-of-sample rank IC of about 0.06 on 20-day relative returns, beyond SUE and reaction. That is useful as one input to a larger multi-signal model, where it does not have to pay its own trading costs. Any such use needs a new ADR, with its own registration and holdout.

Report: `artifacts/call_study/v1/report-v3-h2_25-fd34b676da6f.json`.
