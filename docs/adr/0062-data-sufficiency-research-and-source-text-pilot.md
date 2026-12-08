# ADR 0062 — Audit information timing before adding more market windows

Date: 2026-11-14. Status: research reviewed; outcome-blind coverage audit and text-input pilot executed. No return improvement claimed.

## Research findings and inference boundary

[Christensen, Timmermann and Veliyev, January2026](https://arxiv.org/abs/2601.08962) examine high-frequency after-hours earnings responses and report post-announcement strategy returns consistent with efficient price formation after2016. This is a warning about information timing, not proof our particular data can never be profitable.

[Yu et al., June2026, Fast Numbers, Slow Language](https://arxiv.org/abs/2606.29734) distinguish numerical earnings surprises from later earnings-call language and report that numerical effects are largely eliminated by the next open, while qualitative signals have different timing. Their design aligns news, calls and prices across SP1500. As checked on2026-11-14, the [author repository](https://github.com/piqueyd/Fast-Numbers-Slow-Language) contains a coming-soon notice, not a released downloadable corpus. Do not claim that dataset has been acquired or its results reproduced.

[Meursault et al., Philadelphia Fed WP21-07, revised2022](https://www.philadelphiafed.org/-/media/frbp/assets/working-papers/2021/wp21-07.pdf) study unexpected earnings-call text and find information beyond the classic numerical surprise in their sample. It supports investigating textual innovation, not assuming generic LLM sentiment will yield net profit.

Inference: more ordinary price windows may improve a market estimator yet fail to repair missing announcement information or a late execution clock. Our current market-only action learner cannot test whether event text helps because it does not consume text. Earlier residual-correction experiments tested limited numerical signals and failed; that evidence must remain visible.

## Actual audit of our inputs

Across the same218 event evaluations:

| Input/property | Actual support |
|---|---:|
| Reported revenue-surprise match | 19/218 |
| Forward-guidance growth acceleration | 47/218 |
| Verified analyst EPS-surprise feature | 0/218 |
| Timestamped earnings-call/Q&A input | 0/218 |
| Certified historical consensus snapshot | 0/218 |
| Independent second-price-vendor verification | 0/218 |

Zero here describes the model-ready data contract, not a claim that the underlying exhibits contain no EPS numbers. Revenue growth is not a revenue surprise. Guidance acceleration is not an analyst revision. Release text is not a call transcript.

Entry is a median41.23hours after the saved filing-availability clock, minimum25.49hours, maximum98.88hours. All218 exceed24hours. This measures SEC/source receipt to next-open entry under the existing full-reaction-session strategy, not a verified first-public-announcement timestamp. Public release could have preceded SEC receipt. We cannot move entries earlier without collecting a trustworthy earlier availability clock.

The20-company universe is convenience-selected and largely major surviving companies; it is not a survivorship-free historical cross-section. Price/action cash validation covers32/218 events. The four losing trades independently reconcile, but this does not certify all vendors, corporate actions, filing extraction or representativeness.

Conclusion: the current inputs support engineering/development tests, but there is insufficient evidence that they contain an executable trading edge. Clean accounting does not settle predictive adequacy. Neither dataset size nor this audit guarantees positive returns.

## Data modification actually completed

Created `data_sufficiency_and_text_pilot_20261114` without changing old inputs:

- `event_coverage.json`: per-event timing and feature gaps for218 evaluations.
- `text_evidence_pilot.jsonl`:25 training-period events across20 companies, selected round-robin from earliest2021–2023 available filings without reading outcomes. No return labels or trading targets are exported.
- Hash-verified SEC exhibit text and up to six exact source spans around outlook, guidance, demand, margins and uncertainty. All25 current documents contain candidate spans. Thirteen have a known adjacent prior-quarter source, dated60–120days earlier by financial period. Other priors stay missing.
- Exact character offsets, text/raw hashes, source URLs, source clocks and financial periods. Validate source availability before decision. These are retrieval candidates, not verified semantic interpretations or gold SFT labels.
- `collection_queue.json`:218 company-event requests for timestamped original call/Q&A, basis-matched EPS/revenue expectations, and complete raw-price/action support. No current-consensus backfill is permitted.

This restores existing source text that the numerical model discarded; it does not acquire25 new call transcripts, manufacture analyst estimates or prove a text edge. Human/provider verification and annotation remain necessary before extraction SFT. The pilot contains no future-outcome-driven reasoning targets.

A bounded second-vendor check attempted JPM/WMT Stooq daily CSV endpoints. Both returned non-CSV responses. Save hashes and receipts in `data_vendor_check_20261114`; mark ingestion false and retain `.response` files. No independent prices were accepted. Do not silently convert failure into verified coverage or substitute adjusted prices for raw share accounting.

## Next acquisition and model gate

Prioritize consistently timestamped call/Q&A and matched expectation/actual data over more versions of the same seven-feature learner. Use issuer-hosted originals or a licensed historical provider; preserve publication/update clocks and access rights. Split by company/document/time, keep missing-source strata visible, and acquire missing raw-price/action coverage before claiming full-cohort cash performance. Do not enlarge to illiquid stocks solely to chase reported drift without a corresponding execution model.

After a bounded source pilot passes timestamp/basis/span review, freeze an event-text extractor and one market-plus-event ablation. Evaluate trading return as well as forecast quality with the same execution rules and identical eligible samples. Keep the seven-session strategy as comparator; any new post-call clock/horizon must be separately registered before outcomes are inspected. An untouched cohort remains necessary for promotion.

SFT remains an explicit option for source-verified extraction, followed by later distillation only if a policy teacher is independently validated. No new SFT, RL, paid API or model-weight download was run. Notebook44 reviews the saved audit and pilot.
