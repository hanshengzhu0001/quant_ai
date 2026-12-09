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
