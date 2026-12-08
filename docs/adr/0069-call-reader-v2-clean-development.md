# ADR 0069 — Call reader v2: clean development sample, de-biased signal, registered power

Accepted 2026-12-08, before any v2 read. It supersedes the samples and the test in ADR 0068. Events, links, targets and baselines are unchanged.

## Why

The interim v1 reads (365 calls, 2024–25, all development) showed three design problems:

1. **The development period lies inside GLM's plausible training data.** An apparent edge there (rank IC 0.10, controlled t = 1.72 on 169 calls) cannot be told apart from memory of later prices.
2. **The output is biased and coarse.** 60% of calls scored +1 on a five-point scale. That compresses the ranking and adds a level bias.
3. **There was no registered power, and the test relied on clustered t with few weeks.** Earnings seasons concentrate calls into roughly 20 weeks.

No holdout call was read by v1. v1 was stopped and its reads are kept as `reads.jsonl`.

## Decision

- **Samples.** Development is calls with reaction days 2026-01-01..03-31: 1,390 calls with targets, the Q4-2025 reporting season. The holdout is 2026-04-01..08-31: 2,663 calls, the Q1 and Q2 seasons. Both lie after the period the model plausibly saw.
- **Memory reference.** 400 random 2024–25 calls are read with the same prompt (seed 69). Their IC is compared with the 2026 development IC. A clearly higher pre-horizon IC indicates memorization and argues against using pre-horizon data for anything.
- **Prompt and output.** The model returns `outperform_probability` from 0 to 100 for the next 20 sessions versus the market, with explicit calibration: about half of stocks beat the market, most calls deserve 40–60, and 50 means no view. It is told that results already priced on day one are not evidence. Sub-scores are kept for diagnostics only.
- **Signal.** The within-week percentile of the probability, centred at zero. This removes any level bias and common market moves. SUE and reaction enter the regression the same way.
- **Iteration rule.** The prompt may change only on the development sample. The holdout is read once, with the prompt frozen at the start of holdout scoring, and evaluated once. Failed reads get one uniform retry.

## Registered test on the holdout

- **Primary:** a one-sided within-week permutation test (5,000 draws) of corr(signal, winsorized 20-day target), with p < 0.05.
- **Also required:** in the regression on signal, SUE and reaction (all as within-week percentiles), the signal coefficient has week-clustered t ≥ 2 and the same sign as in development.
- **Power:** at 2,663 calls the minimum detectable IC (5% two-sided, 80% power) is about 0.054. A true edge smaller than that is likely to be missed. "Not live" therefore means "no edge of at least about 0.05 IC", not "no edge at all".
- **Reported, not decisive:** tercile mean targets, the 60-day target and the distribution of probabilities.
