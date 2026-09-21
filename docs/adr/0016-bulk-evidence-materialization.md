# ADR-0016: Bounded bulk evidence materialization for SFT readiness

- Status: Accepted
- Date: 2026-09-21

The decision-only SFT v1 dataset supports AAPL, MSFT and NVDA. SPY is excluded:
an ETF cannot inherit issuer revenue, earnings and EPS requirements, and a
point-in-time holdings/NAV profile is not yet implemented. The exclusion and its
reason are persisted in label and materializer manifests.

Prices extend from 2023-01-01 through an end-exclusive 2025-06-02 request. Label
thresholds remain frozen on outcomes fully mature by 2024-10-30. The validation
boundary is selected deterministically as the earliest mature label date that
makes both the 120-sample validation and 120-sample test gates feasible. Crossing
labels remain purged; the boundary is not tuned on prediction performance.

Notebook 17 creates a readiness queue for 1,000 train, 120 validation and 120 test
samples. The CPU materializer is date-major, checkpointed after every sample and
bounded to 250 samples per invocation. It reuses immutable URL-keyed SEC and FRED
responses. Each issuer's complete market history is downloaded once for the queue
range, content-hashed, indexed, and reused for every decision date and resumed
batch. Three repeated failures become terminal and remain visible; blocked samples
are never counted as accepted.

Every compact still passes the existing point-in-time and coverage audits. The
materializer does not invoke Gemini and does not launch training. A refreshed
immutable readiness manifest must independently meet `1000/120/120` before any
A100 allocation. Passing that numeric gate prepares only a five-class
decision-only SFT baseline; it does not provide reasoning or citation supervision.
