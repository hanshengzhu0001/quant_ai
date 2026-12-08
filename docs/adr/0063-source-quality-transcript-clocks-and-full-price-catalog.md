# ADR 0063 — Repair source quality and registered price coverage

Date: 2026-11-15. Status: source assessment executed; input repairs completed, missing historical availability remains blocked. No new policy performance claim.

## Findings and repairs

### Existing text packets need stricter retrieval

The previous25 training-period exhibit packets contain138 keyword-selected passages. Inspection found financial tables and unrelated initiatives among them. A financial metric, forward-guidance marker and target-period context are now required; boilerplate/risk disclaimers are rejected. Rescanning the same source text yields64 candidates across21 documents. Retain exact offsets, source hashes and rejected-candidate reasons. These rules improve retrieval precision mechanically; they do not verify semantic interpretation or establish gold SFT labels. Old packets remain intact.

### Actual transcripts were obtainable, but their historical versions are not verified

Acquire four issuer-hosted Walmart management-call transcripts: FY2022 Q1/Q2 and FY2023 Q1/Q2, corresponding to calls in2021/2022; add JPMorgan's1Q2021 transcript. Selection is by issuer archive and early financial periods, not subsequent P&L. All five match events in the existing records. PDFs, extracted text, hashes, archive/index captures and download receipts are saved under `transcript_source_pilot_20261115`.

Primary sources: [Walmart financial-results archive](https://stock.walmart.com/financial-information/financial-results), [JPMorgan1Q21 transcript](https://www.jpmorganchase.com/content/dam/jpmc/jpmorgan-chase-and-co/investor-relations/documents/quarterly-earnings/2021/1st-quarter/1q21-earnings-transcript.pdf).

Do not equate the printed call date with publication of the downloaded bytes. Examples: Walmart's August16,2022 call PDF has creation metadata dated August25,2022 and modification metadata in2025; JPMorgan's April14,2021 call PDF has creation metadata on April16. Two other Walmart PDFs have2025 modification metadata. Early metadata, conversely, does not prove public availability either.

Metadata are warnings, not independently trusted publication timestamps or proof that all spoken content changed. Require an archived contemporaneous version, verified publication/version evidence, or a separately timestamped original audio source and permitted transcription route. No such evidence was established in this bounded pilot. All five are quarantined from historical inference. Training-use rights and gold targets are also unverified; issuer hosting alone is not treated as a general SFT license.

`source_text_quality_20261115` holds refined exhibit candidates, rejected reasons and transcript inventory/clock blockers. It does not merge quarantined text into old model artifacts or retrain an LLM.

### Twelve issuer price snapshots were omitted from the cash catalog

The earlier eight-company cash receipt was not the full extent of locally saved raw data. Original, hash-pinned snapshots for IBM, ORCL, KO, PEP, XOM, CVX, CAT, HD, CSCO, MCD, UNP and PNC already existed in the source lineage. The cash replay used a narrower catalog. Earlier wording that these raw files were unavailable was too broad; they were unregistered for that replay.

Create `full_price_action_inventory_20261115`:20 issuers plus SPY, raw price windows covering all218 sealed event decisions. Do not adjust original values or fill gaps with synthetic prices. Enforce existing next-open/seven-session clocks, source hashes and no unsupported later split-normalization. Check base plus one-session-delay windows for dividend payment evidence.

203/218 events pass these price/action checks before overlap reservation; fourteen distinct dividend evidence requests remain, plus an unsupported split-basis event. This is eligibility, not a new executed backtest. It cannot be directly compared with32/218 after the earlier different period/universe restrictions.

### Two primary dividend records added

Download [IBM's dividend-history table](https://www.ibm.com/investor/governance/ibm-cash-dividends), retain raw HTML and exact rows. Verify $1.67 payable March10,2025 with record date February10,2025; and $1.68 payable March10,2026 with record date February10,2026. The two ex-dates come from existing price-feed events and match these post-T+1 record dates; no pre-T+1 ex-date is inferred from a record date.

The supplement is accounting-only, not an input feature backfilled into historical decisions. Source-row amount/payment operands and payload hash are validated. `full_price_action_inventory_patched_20261115` raises pre-overlap support to205/218 and reduces the unresolved dividend queue to12. TI's public dividend page returned403 to direct and page-open retrieval; search snippets were not promoted to primary captured records. The unresolved requests remain visible.

Canonical final inventory: `full_price_action_inventory_complete_20261115`. Reuse the later, already hash-pinned eight-company cash snapshots alongside the twelve other issuer snapshots, so all21 series including SPY share a2026-11-06 endpoint. This avoids mixing earlier original eight-company training snapshot endpoints with the longer new-issuer cash period. Eligibility remains205/218. No fresh price values, vendor substitutions, target edits or return-based selections were introduced. Earlier inventory receipts remain as intermediate provenance.

## What remains necessary

- Verify the12 missing dividend payment schedules and reconstruct the remaining historical split share basis. The complete20-company inventory is available, but all218 cash windows are not yet executable under the current strict contract.
- Replay all supported windows with one newly registered20-sleeve capital convention and identical eligible samples for learned/cash/fixed policies. Do not recycle the old eight-sleeve result as a full-cohort performance claim.
- Verify historical transcript publication/version clocks before deriving features at earlier decision times. Keep full text, current version provenance and review candidates separate from point-in-time approved model inputs.
- Obtain more consistently basis-matched EPS/revenue expectations and actuals, not current estimates substituted for unavailable history. Keep absence visible.
- Current action-value learning still consumes market features only. New text must pass review and a frozen incremental-information test before it can support extraction SFT or become part of a trading teacher. Do not infer that data additions guarantee positive P&L.

No independent holdout was created or evaluated. No SFT/RL, paid model calls, paper-trading or live trades occurred. Notebook44 displays completed source/coverage assessment without redownloading or retraining. Original sources,32-event receipt and previous model outputs remain intact.
