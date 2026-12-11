# ADR 0078: Memory-screened 2024 holdout for the frozen v2 signal

Status: registered 2026-12-10, before any 2024 call outside the ADR 0069 memory probe has been read.

## Why

Every 2026 sample is used, and live data takes months. The 2025 samples may carry GLM memory. Recent work on lookahead bias gives tools to measure that memory per call instead of discarding whole years:

- **Gao, Jiang, Yan, "Detecting Lookahead Bias in LLM Forecasts"** (arXiv 2512.23847)
  - The model is asked whether a firm's price went up or down after a date, and the probability it puts on "up" or "down" (versus "unknown") measures memorization.
  - The test is the interaction of signal × memorization; a positive interaction means contamination.
  - In their data, LLM news signals predicted returns only in the high-memorization half (θ 0.306, t 3.59) and not in the low half (t −0.33).
  - Their measure needs token log-probabilities.
- **Engelberg, He, Lv, Manela et al., "Lookahead Bias in LLMs: Measurement and Mitigation"** (arXiv 2612.05165)
  - A separate model instance tries to identify the firm and date from masked text.
  - Memory is larger for large firms (identification 0.24% vs 0.02% in news; 0.85% vs 0.03% in 10-K text), longer horizons (recall correlation 0.05 daily, 0.20 monthly) and larger models.
  - Numbers in the text can identify a firm on their own; Levy (2026) says sales and net income identify more than 99.9% of annual announcements.
- **He, Lv, Manela, Wu, "Chronologically Consistent LLMs"** (arXiv 2502.21206)
  - A 1.5B model trained only on text available at each date matched Llama 3.1 8B on news-based return prediction (Sharpe 4.92 vs 4.90, difference not significant).
  - So a model trained only on past text is a viable cross-check. It is the subject of a later ADR, not this one.
- **Zhang & Zhou** (SSRN 6712298) apply time-consistent LLMs to earnings calls. SSRN blocked access, so it was not read and nothing here relies on it.

The 2024 calls on WRDS are the largest unread pool: about 6,000 (going by 2025: about 3,000 per half-year), all with full CRSP, Compustat and I/B/E/S coverage. The only 2024 calls read so far are in the ADR 0069 memory probe, and those are excluded.

## Design (frozen)

### Sample

- Capital IQ earnings calls with d0 from 2024-01-02 to 2024-12-31.
- CRSP universe at the prior month-end.
- Every call read before in any form is excluded: the ADR 0069 memory probe and all v1 reads.

### Signal and book

- **Signal:** the frozen v2 prompt and GLM settings; long if the probability is ≥ 57, short if ≤ 53.
- **Book:** the ADR 0073 repaired event book. Prices are CRSP daily with delisting returns, so there is no survivorship bias. Beta and factor score are point-in-time.

### Memory measures (per call)

1. **Recall probe.** A separate GLM query gives the company name, ticker and d0, and asks whether the stock beat the S&P 500 over the next 20 trading days: `up`, `down` or `unknown`.
   - If the proxy returns log-probabilities, use LAP = P(up) + P(down), as in Gao-Jiang-Yan.
   - Otherwise, use a black-box flag: `known` = 1 if the answer is up or down.
   - Recall accuracy is reported by half-year, by size tier and against a 2026 Apr–Aug placebo of 300 calls, where memory should be absent.
2. **Identification probe** on a random 500 calls: the masked text that the reader sees, with the question "Name the company and fiscal quarter". The identification rate is reported by size tier.

### Screened sample

The screened sample is every call where the recall probe answers `unknown` (black-box) or where LAP is below the 2026 placebo's 95th percentile (log-probability version).

## Tests (each evaluated once)

1. **Contamination test** (Gao-Jiang-Yan Eq. 9, adapted). On all 2024 calls, regress the 20-day return on the within-week rank of the read, the memory measure, and their interaction. Use week fixed effects and week-clustered standard errors.
   - A one-sided p < 0.05 on the interaction means GLM memory inflates the signal. The full 2024 sample is then not admissible, and only the screened sample counts.
2. **Primary, on the screened sample.** These are the ADR 0073 and 0075 rules.
   - **Signal:** a partial test with factor score, SUE and reaction controls. Pass: p < 0.05, t ≥ 2, positive.
   - **Book:** pass if net > 0, costs are under half of hedged gross, and net > 0 with double costs.
   - **Size:** if the screened sample has fewer than 1,500 calls, the result is inconclusive.
3. **Reported, not judged:** the same tests on the full 2024 sample and on the excluded (`known`) calls. The gap between them is an upper bound on memory, as in Engelberg et al.
4. **Secondary: intraday market features (amendment of 2026-12-10, before any 2024 read).** Source: WRDS TAQ, or, if TAQ is not licensed, the nearest WRDS intraday product, recorded here before use.
   - **Features per call** (US/Eastern, regular session, NBBO midquotes; computed without the read):
     - `post_call_ret`: return from the last midquote before the call starts to the d0 close, minus SPY over the same span. Calls after the close use the next session, open to close.
     - `abn_volume`: d0 share volume divided by the median daily volume over the prior 20 sessions, in logs.
     - `close_half_spread_bp`: the median NBBO half-spread over 15:50–16:00 ET on the entry day.
   - **Model:**
     - Pooled OLS of the 20-day return on the within-week ranks of v2 probability, `post_call_ret` and `abn_volume`, plus `rank(p) × rank(post_call_ret)`.
     - Fit on screened calls with d0 in 2024 H1. Evaluate the out-of-sample prediction on screened calls with d0 in 2024 H2.
     - The model is frozen after the H1 fit; no other specification is tried.
   - **Pass:** in H2 the model's within-week rank IC is above v2 alone, by a paired within-week permutation test with p < 0.05. The book on the model's top and bottom third (with the same slots, hedge and costs) also passes the ADR 0073 book rules.
   - **Costs:** every book in this ADR, primary included, is also reported with `close_half_spread_bp` per trade in place of the 5/10 bp tiers. The pass rules use the tiers, as registered; the measured-spread version is reported beside them. If TAQ is unavailable, the tiers alone apply.
   - The primary test (2) is unaffected by this amendment.

## Reading the result

- **Both pass and the contamination test is negative:** the evidence base grows from about 2,700 clean calls to several thousand, with clean prices and factors. This is enough to start the cost-aware construction work and the embedding work.
- **The screened sample fails but the `known` calls pass:** the 2025 results were largely memory. The call line then rests on live data alone.

## Cost

- About 6,000 reads (about 10 hours on the proxy, resumable).
- 6,300 short recall probes and 500 identification probes.
- No new data purchases.

## Addendum: memory measure decided (2026-12-10, before any probe or 2024 read result)

- The proxy returns token log-probabilities on `/v1/chat/completions`, but GLM always reasons before answering.
  - Thinking could not be switched off (`thinking`, `chat_template_kwargs` and `reasoning_effort` were all ignored).
  - Assistant prefill and raw completions were refused (HTTP 400 and 500).
- After reasoning, the answer token is near-deterministic, so the probability at the answer position is close to 0 or 1 and gives no graded LAP.
- **Decision:** the registered black-box measure applies. `known` = 1 if the recall probe answers up or down. The answer-token probability is stored per call for reference only.
- Recall prompt (fixed):

  > Over the 20 trading days after {d0}, did {company} ({ticker}) stock beat the S&P 500? If you do not recall, answer unknown. Respond with one word: up, down, or unknown.

  It is sent with temperature 0 and max_tokens 1,500. `{ticker}` is the CRSP ticker on d0.
- Two smoke tests, not part of any sample:
  - Meta after 2024-02-01 returned "up". This is a famous post-earnings jump, so memory is present.
  - Meritage Homes, asked about a single day, returned "unknown".

## Addendum: second holdout, 2026-08-15 to 2026-09-30 (registered 2026-12-10, before any of these calls is read)

- **Why:** calls with d0 between the ADR 0069 holdout (ended 2026-08-14) and the ADR 0070 Q3 sample (began 2026-10-01) have never been read or looked at. They postdate GLM's training, so no memory screen applies.
- **Sample tag `s26`:** Capital IQ earnings calls with d0 from 2026-08-15 to 2026-09-30, CRSP 2025-12 universe. Every call read before is excluded.
- **Signal and book:** frozen v2 (≥ 57 long, ≤ 53 short); ADR 0073 event book. Prices come from yfinance, with 2025-12 tickers (survivorship, as in ADR 0074/0076). Factor score and beta are from 2025-12.
- **Costs:** 5/10 bp tiers for the pass rules. Measured TAQ close half-spreads (`taqm_2026`) are reported beside them, as in test 4.
- **SUE:** I/B/E/S ends 2026-08-20. If under 80% of calls have SUE, the signal test drops SUE: controls are factor score and reaction, `without_sue`.
- **Evaluation:** once, with `call_overlay evaluate-v2 --sample s26`, after scoring completes.
  - The pass rules are those of test 2.
  - Expect a few hundred calls. If n < 500, the result is reported but not judged alone, and is pooled with the screened 2024 sample in a combined partial test with a sample indicator.

## Amendment: proxy lost, evaluation re-specified (2026-12-10, before any return of either sample is seen)

- **What happened:** the course ended. From 2026-12-10 17:31 EST the course proxy returns HTTP 401 to every request, including a freshly loaded key. Access is not expected back.
- **State at loss:**
  - y24: 4,403 of 6,431 calls have a valid v2 read; 55 errored; about 2,000 were never read.
  - s26: all 147 calls read.
  - No recall or identification probe was run. No return, book or test of either sample has been computed.
- **Consequences:**
  - The memory screen (test 1 contamination test, the `known` flag, the identification probe) cannot be run. The screened primary (test 2) is void.
  - Missing y24 reads are missing because of when the proxy stopped (read order), not because of outcomes. The 4,403 read calls are treated as missing at random.
- **Evaluation, once each:**
  1. **y24, unscreened:** the test 2 signal test and book on the 4,403 read calls, all calls, no memory split. Reported as *unscreened 2024*: it is not clean evidence and cannot pass or fail the call line, because memory cannot be ruled out (2024 is inside GLM's training data).
  2. The TAQ secondary model (test 4) is run on the same 4,403 calls as registered (fit 2024 H1, test H2), with the same unscreened label.
  3. **s26:** `evaluate-v2 --sample s26` as registered (`without_sue` if SUE coverage < 80%). It is clean, but with n = 147 the minimum detectable IC is about 0.23, so a null is the expected outcome and is not read as evidence against the signal. Pooling with screened y24 is dropped, since no screened sample exists.
- **Decision use:** neither result decides capital. Both are reported in full whatever they show. Capital still depends on the ADR 0075 prospective test, which now needs a replacement GLM endpoint that passes a parity check against stored v2 reads (separate ADR).

## Result (2026-12-10, single evaluation under the amendment)

| | y24 unscreened | s26 clean |
|---|---|---|
| Calls read | 4,403 | 147 |
| Long / short | 1,117 / 2,200 | 53 / 55 |
| Partial IC (factor, reaction; no SUE) | 0.189 (t 12.5, n 4,402) | 0.212 (t 3.36, n 144) |
| Partial IC with SUE | 0.189 (t 12.4) | not run: SUE on 20 calls |
| Permutation p (one-sided) | 0.0002 | 0.006 |
| Book net, 20-day hold | +47.6%, Sharpe 4.34, max DD −3.9% | +0.66%, Sharpe 2.14, max DD −0.4% |
| Double cost | +44.2% | +0.59% |
| All next-day entry | +42.3% | +0.87% |

- **y24:** much stronger than any clean sample (H1-2025 IC 0.133, h26 book Sharpe 1.09). A Sharpe above 4 on 2024 is what memory leakage would look like. Per the amendment it is unscreened and not evidence.
- **s26:** a clean IC of 0.21 is significant at p 0.006, above the expected detectable level. It agrees with H1-2025 and h26. The book is small because 147 calls fill few of 200 slots over six weeks. It is reported, not used for capital.
- The TAQ secondary model (test 4) and measured-spread costs are not yet run.
- Fix: `call_overlay.py` main guard moved after `evaluate_v2_book` (CLI raised NameError). s26 `primary` skipped (too few SUE clusters), as the ADR's `without_sue` rule anticipated.
