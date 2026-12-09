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

## Result, 2026-12-08

**Verdict: the holdout passes all three registered conditions. The call reader is live at roughly 0.08 rank IC on a 20-session horizon.**

| | Memory reference 2024–25 | Development 2026 Q1 | Holdout 2026 Apr–Aug |
|---|---|---|---|
| Calls evaluated | 394 / 400 | 1,361 / 1,390 | 2,627 / 2,663 |
| Weeks | 51 | 13 | 20 |
| Minimum detectable IC | 0.141 | 0.076 | 0.055 |
| Rank IC | 0.147 | 0.049 | **0.080** |
| Permutation p, one-sided | 0.002 | 0.026 | **0.0002** |
| Signal t, clustered, with SUE and reaction | 3.07 | 1.75 | **3.43** |
| IC after SUE | 0.114 | 0.055 | 0.069 |
| High minus low tercile, 20-day relative | +2.87 pp | +1.76 pp | +2.35 pp |
| Mean probability; share in 40–60 | 52.6; 90% | 53.5; 95% | 54.4; 93% |

- **Registered test:** permutation p = 0.0002 < 0.05; controlled t = 3.43 ≥ 2; positive sign, matching development. **Pass.**
- **Memorization:** the pre-horizon IC (0.147) is about three times the clean development IC (0.049). Pre-horizon LLM results, including v1's 0.10, are not evidence. Only post-horizon samples count.
- **Calibration** fixed the v1 optimism: means are 52–54 and the signal is used only as a within-week rank.
- **Incremental value:** SUE is insignificant in the holdout regression (t = 1.02). The signal is not a restatement of the earnings surprise.

### Deviations to disclose

- **Proxy outages** halted holdout scoring twice. Scoring resumed with the frozen prompt, skipping completed reads; 36 failed reads were retried once, uniformly. 36 calls remain unread or without targets.
- **Partial look.** After the first outage, the evaluation was run once on 258 holdout calls (5 weeks; IC 0.217, t 2.66) before the shortfall was noticed. Nothing was changed as a result, and the prompt and test stayed frozen. The full-sample evaluation above is the registered one.

### Limits

- **No trading result is claimed yet.** No costs, capacity or portfolio construction have been tested, and the high and low terciles both have negative mean targets against SPY in the holdout. The edge is relative, so a tradeable version must be long-short or market-hedged.
- **This is one holdout of 20 weeks from one model version.** A GLM update changes the reader and requires re-validation.
- **Next:** a pre-registered paper long-short on the 2026 Q3 season (calls from October 2026), with costs, before any capital.

Report: `artifacts/call_study/v1/report-v2-holdout-754bd52823a0.json`.
