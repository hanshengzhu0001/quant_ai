# ADR 0065 — Replay the GLM allocation policy offline; score timing, not exposure

Accepted 2026-12-07. Extends [ADR 0064](0064-quant-models-and-paper-allocation.md). Registered before any historical GLM response was collected.

## Problem

The forward book gives one GLM observation per week, and only disagreement weeks carry information. Paired weekly differences between a 10 pp tilt and equal weights have a standard deviation of about 0.084%. Even an oracle that picks 40/50/60 with hindsight would need about 18 weeks to reach t = 2. An allocator capturing 20% of the oracle edge would need about 450 weeks. The first forward day (December 7) illustrates the problem: GLM minus router was −$6.06. That is $1,000 of extra exposure times the SPY move plus $1.00 of costs. It contains no information about allocation skill.

## Decision

1. **Offline policy replay.** The registered `glm-allocation-v1` packet has four undated numbers. Query GLM once on each historical disagreement packet with the exact forward prompt: 1,023 in total (774 in the holdout, 249 from 2019-01-25 to 2026-11-06). Collection runs the holdout first. The prompt now comes from the shared `desk_manager.allocation_prompt`. A test checks it against the sealed December 4 receipt. The decision date is stored locally and never sent. Invalid responses fall back to equal weights, as in forward. Transport failures halt the run so it can resume. Responses go to `artifacts/model_desk/glm_policy_v1/responses.jsonl`, append-only.
2. **Exposure split.** For any candidate minus control, `Σ Δexposure·r = n·mean(Δe)·mean(r) + Σ(Δe−mean)(r−mean)`. The first term is the static extra exposure, which SPY or cash can buy. The second is timing, the only evidence of allocation skill. Weekly scoring uses gross open-to-open intervals. Books still charge 5 + 5 bp. The daily forward report (`desk_close`) now publishes the same split for GLM minus router on overnight and intraday legs. With one instrument the daily residual is always zero by construction, so only the cumulative timing term is informative.
3. **Periods.** The primary period is `holdout_1994_2017`: 774 disagreement packets, from 1,247 weekly decisions between 1994-02-11 and 2017-12-29. The SPY bars run from 1993-01-29 to 2018-12-31; they were fetched on 2026-12-07, are content-addressed and have not been used by any earlier study. `pre_2024` (163 disagreement packets) and `from_2024` (86) use the catalog snapshot. Both informed earlier research, and `pre_2024` trained the router. They are secondary. The router is the registered 2019–2023 fit throughout, so it is out-of-sample in the holdout. GLM pretraining may contain SPY history even without dates.

## Registered reading of the result

Primary statistic: GLM-minus-equal timing in `holdout_1994_2017`, in annualized pp, with a 95% circular 8-week block-bootstrap interval.

- **Drop the GLM arm** if the holdout timing interval vs equal lies wholly below zero, or if GLM matches the deterministic adaptive rule on at least 90% of holdout disagreement weeks. In the second case, keep the deterministic adaptive rule and stop paying for the model.
- **Keep it as a forward challenger** only if the holdout timing point estimate is positive vs both equal and constant tilt and is not below the adaptive rule's timing. In addition, neither secondary period may have a timing interval vs equal wholly below zero.
- **Otherwise inconclusive:** keep forward logging, but do not promote GLM. The next GLM version must use a new packet, a new policy ID and its own replay.

## Reference point before collection

A stand-in that copies the adaptive rule was run on 2026-12-07, before any GLM response. The real GLM matched the adaptive rule on December 4.

| Period | Adaptive minus equal, timing | 95% CI, pp/yr | Minus constant tilt | Minus router |
|---|---:|---:|---:|---:|
| holdout_1994_2017 | +5.33 pp | −0.04 to +0.49 | +12.53 pp (CI +0.16 to +0.92) | +13.67 pp (CI +0.15 to +1.00) |
| pre_2024 | −3.03 pp | −1.05 to −0.16 | −1.08 pp | −4.83 pp |
| from_2024 | −2.52 pp | −1.73 to −0.28 | −2.16 pp | −2.64 pp |

The sign flips between the untouched holdout and the reused 2019–2026 sample. Judged on 2019–2026 alone, adaptive would have looked significantly harmful and the router best. The router is worst in the holdout. This is why the primary period is the holdout, and why a model chosen on 2019–2026 should not be promoted.

## Commands

```sh
python -B -m quant_ai.desk_glm_policy plan
COURSE_API_KEY=... python -B -m quant_ai.desk_glm_policy collect [--limit N]
python -B -m quant_ai.desk_glm_policy evaluate
```

## Result, 2026-12-08: drop the GLM arm under the registered rule

All 1,023 packets were collected: 1,001 proposals and 22 schema failures, which fell back to equal weights. Report: `artifacts/model_desk/glm_policy_v1/report-903dbc355d41749b.json`.

GLM matched the deterministic adaptive rule on 95% of holdout disagreement weeks (94% in pre_2024, 99% in from_2024). That exceeds the 90% drop threshold. Its timing minus adaptive was +0.04 pp in the holdout (CI −0.07 to +0.06 pp/yr), so it adds nothing measurable beyond the rule.

| Period | GLM minus equal, timing | 95% CI, pp/yr | Net return: GLM / adaptive / equal |
|---|---:|---:|---|
| holdout_1994_2017 | +5.37 pp | −0.03 to +0.50 | 160.45% / 159.28% / 143.02% |
| pre_2024 | −2.95 pp | −1.01 to −0.20 | 25.74% / 25.53% / 28.78% |
| from_2024 | −2.43 pp | −1.69 to −0.26 | 13.50% / 13.37% / 14.84% |

Decision: stop paying for GLM in this allocation slot. The deterministic adaptive rule is the replacement candidate. It wins on the clean holdout and loses on 2019–2026, so its own value is unresolved. Fixed 50% SPY beat every allocator on return in all periods, at a larger drawdown.

### Applied 2026-12-08

The fourth forward book is now `adaptive`. Starting with the next weekly seal, `desk_attribution seal` no longer requires a GLM receipt and seals `record["adaptive"]` from the shadow snapshot. The 2026-12-04 GLM seal (30%) equals that week's adaptive target. Forward scoring checks this against the sealed shadow receipt and carries the posted ledger forward unchanged under the new name. The daily report compares adaptive with router. `desk_manager` stays in the repository for audit but is no longer part of the weekly procedure.
