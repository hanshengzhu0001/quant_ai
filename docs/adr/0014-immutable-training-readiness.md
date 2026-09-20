# ADR-0014: Immutable training-readiness dataset

- Status: Accepted
- Date: 2026-09-20

## Context

Five-class price labels cover many daily dates, while citation-ready evidence exists
for only a small set of AAPL replay dates. Counting labels as training examples would
hide this mismatch and allow targets without point-in-time inputs into SFT.

## Decision

The dataset builder joins only exact `(ticker, decision_date)` keys between
`trading-r1-forward-v1` labels and the current compact extractor version. It rejects
unmatured labels, calibration-boundary rows, validation labels maturing after the
validation boundary, future facts, failed evidence gates, legacy compacts and
conflicting current compacts.

Training labels remain under the JSONL `target` field; evidence and decision time
remain under `input`. Each sample records compact and label hashes. The builder
refuses to overwrite an output directory and writes hashes for both `dataset.jsonl`
and the final manifest.

The initial readiness gate requires 1,000 train, 120 validation and 120 test pairs.
Missing eligible pairs become an evenly spaced, ticker-balanced evidence collection
plan. The plan is a data acquisition queue, not a performance sample. Validation
ends on 2024-12-31; its forward outcomes must mature by that date. Later mature rows
belong to test. Existing known fold results remain diagnostic and cannot regain
prospective status through this dataset rebuild.

Queue generation is capability-aware. The current point-in-time evidence profile is
implemented only for AAPL; MSFT, NVDA and SPY labels are reported as unsupported and
cannot silently enter an executable collection queue. Their issuer/ETF-specific
fundamental topics and source policies must be implemented first.

## Consequences

Notebook 15 runs locally or in Colab on CPU without Gemini. SFT stays blocked while
any declared split is below its gate. Lowering the threshold merely to pass readiness
requires a new ADR and does not support a Trading-R1-scale reproduction claim.
