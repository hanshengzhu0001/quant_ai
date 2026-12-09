# ADR 0077: Real-time transcript feed and live paper trading (amends ADR 0075)

Status: registered 2026-12-09, before any call in the ADR 0075 window has been read.

## Why

WRDS Capital IQ transcripts arrive about a month late, which pushes the ADR 0075 decision to May 2027. Financial Modeling Prep (FMP) publishes transcripts within hours of the call. With FMP, the paper book can trade in real time and the evaluation moves to about mid-April 2027.

## What changes

- **Source:** FMP `earning-call-transcript`, keyed by the FMP earnings calendar. Universe: tickers in the CRSP 2025-12 mapping already used in ADR 0074/0076.
- **Text layout:** `live_paper.compose_fmp` turns FMP "Speaker: text" lines into the same PREPARED REMARKS / Q&A layout and masking as Capital IQ. Q&A starts at the first operator turn that mentions questions. Speakers introduced by the operator are analysts.
- **Entry:** the close of the first session after both the call and the finished read. This is what a live trader could do. It replaces the ADR 0073 timing rule, which assumed reading at the call.
- **Ledger:** `artifacts/live_paper/v1/ledger.jsonl`, append-only. Each line carries a timestamp and the hash of the read text. `status` prints counts only, never returns.

## Unchanged

The v2 prompt and GLM settings; the thresholds (≥ 57 long, ≤ 53 short); 1/200 slots; 20-day hold; ex-ante beta hedge; 5/10 bp costs; borrow; the window (2026-12-01 to 2027-03-31); the pass rules of ADR 0075.

## Gate before trading: text parity

Re-read 60 random 2026 Apr–Aug calls from FMP text and compare with their Capital IQ reads. This uses reads only, never returns.
- **Pass:** Spearman ≥ 0.7 and the mean difference within ±2 points. Paper trading then starts.
- **Fail:** stop. Fix the layout, record the fix here, and run the gate again on a fresh draw of 60 calls.

## Evaluation

Run `python -m quant_ai.live_paper evaluate` once, after the last window trade exits (about mid-April 2027). The pass rules are those of ADR 0075.
