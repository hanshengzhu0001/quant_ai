# ADR 0029 — Diagnose anchor dominance before changing provider

Accepted 2026-11-05. Offline audit of the imported eleven AAPL v4 decisions.

All eleven trader proposals are HOLD. Final decisions agree with the deterministic
anchor on 10/11 dates and simple positive/negative twenty-day momentum on 8/11.
The two executed BUY windows both override trader HOLD, both assign BUY probability
0.85, and self-report market weights 0.95 and 0.80. Agreement supports an anchor-
dominance hypothesis, not a proof of causal dependence. Saved v4 inputs precede
later quarterly-evidence repairs; February decisions use old annual financials.

The v4 final prompt imposes fresh-citation justification for disagreeing with the
anchor, but not an equivalent requirement for agreeing. Its prohibition against
interpreting overbought readings as bearish was sometimes turned by the model into
an unjustified bullish inference. Absence of reversal evidence is not evidence that
continuation has probability 0.85. Citation-ID validity is not semantic entailment.

Fixed-50%-exposure losses differ from the model's suggested 15% and 10% exposures.
The replay measures a standardized policy, not the original risk sizing. Natural-
language invalidation conditions were not executable stops and must not be added
retroactively after seeing the losses. No causal news attribution is established.

Freeze the experiment in configs/replay_ablation_plan.json. Keep old v4 prompts,
inputs and outcomes unchanged. Compare provider alone under identical v4 prompts;
separately compare neutral single-agent GLM with/without anchor. Candidate rules
require symmetric evidence, separate uncertainty from neutral return forecasts,
and prohibit age-only priced-in claims. No inference or training is authorized by
this configuration automatically. No new claimed performance follows from a new
provider. Course quota is unverified; usage budgets still apply.

Keep these eleven dates diagnostic. Evidence repair and later untouched evaluation
are separate stages. Improvement is an empirical goal, not a guarantee.

## Compact GLM transport pilot

The first neutral request exhausted 4096 output tokens while returning thinking
blocks despite thinking being requested disabled. Preserve that failed attempt.
Use compact-forecast-v1 for a separate transport pilot: three probabilities, short
rationale, supporting/opposing short fact IDs and missing information. Derive
argmax action/confidence locally. Preserve every fact's statement/date/value/unit/
calculation and a reversible ID map; original evidence bytes remain archived.
No modality-weight or position-size claims are generated. Default maximum is one
request; paired mode requires an explicit flag. This direction-only pilot has no
frozen numerical neutral threshold and must not be included in formal label or
portfolio comparisons until that protocol is specified. No automatic retries.

## Threshold-defined diagnostic batch (2026-11-06)

Freeze glm-threshold-diagnostic-v1 for all eleven original inputs, including a
fresh threshold-defined pair for the first date. The earlier direction-only pilot
is excluded. Return bins match the historical evaluator: T=max(0.001,0.5*s20*sqrt(7)),
using only 20 close returns through decision time, sample standard deviation.
BUY r>T, SELL r<-T, HOLD inclusive boundaries. Fees are separate from price labels.
Full snapshot is available to the deterministic preprocessor, but future rows and
outcomes are never supplied to inference; tests enforce threshold invariance.

Freeze every prompt and compact hash before requests. At most 22 requests, 4096
output tokens/request; stop on failure, no repairs or automatic retries. Metered-
token stop is checked before each request (not a hard aggregate-token cap).
Explicit future-information requests and future facts block output; regex screening
is limited and is not entailment validation. Keep raw structured outputs and reasons
for rejection. Regardless of passing, these reused dates remain development-only
and formal_backtest_eligible=false. Prediction expansion cannot establish improvement.

## Proxy verification and continuation

2026-11-06: local course handoff only configures CLI MAX_THINKING_TOKENS=0;
it does not establish direct API enforcement. Two small live probes both returned
thinking blocks and text `4`: disabled thinking with max_tokens=8192, and disabled
thinking plus reasoning_effort=low with max_tokens=256. Thus 8192 is accepted but
no effective thinking suppression is demonstrated. Do not infer backend model or
maximum context length. Probe metadata is archived without thinking text or secrets.

Resume only failed/pending arms with identical frozen prompt hashes, same schema,
8192 output cap and longer transport timeout. Prior succeeded arms are reused;
old failed reports stay unchanged. Record mixed output budgets as a comparison
limitation. No automatic retries or future outcome scoring. The previously failed
Jan10 anchor completed using 3788 tokens: this does not isolate the cause of success.
