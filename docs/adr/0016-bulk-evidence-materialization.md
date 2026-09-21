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

## Earnings gaps and resumability repair

The first 50-row batch accepted 48 rows and blocked NVDA on 2023-02-23/24:
the latest earnings announcement preceded the next structured financial filing.
Extractor v3.3 reads NVIDIA's explicitly labelled quarterly GAAP summary from
the captured SEC earnings exhibit. It requires consistent fiscal-period headers,
USD-million / per-share units, a delimited GAAP section and every required metric.
Unsupported formats and incomplete/conflicting tables remain blocked. Availability
uses the original SEC acceptance timestamp; subsequent financial filings cannot
repair an earlier cutoff. EPS remains as reported, with no implicit split restatement.

On resume, notebook 17 restores the original readiness path, labels and boundary
from the checkpoint and verifies hashes. It no longer regenerates a conflicting
readiness queue after a kernel restart. Cached old-version samples are re-extracted
into version-specific subdirectories; original artifacts and checkpoint repair
history are retained. This migration makes no external requests. Normal pending
collection follows in bounded batches (default five batches of 50 attempts).

Extractor v3.4 adds the corresponding Microsoft unaudited income-statement
format. It selects only the first three-month GAAP column, computes gross-margin
percentage from quarterly gross margin and revenue, validates the fiscal quarter,
and rejects missing or ambiguous metrics. HTTP 429/5xx collection errors receive
a separate ten-attempt retry budget; other failures remain terminal after three.
Every failed attempt remains recorded in the checkpoint.

Extractor v3.5 replaces Apple's fragile flattened-text annual path with the
hash-verified inline-XBRL duration/context parser already validated for quarterly
filings. Annual-only windows now retain product, Services, regional and
consolidated GAAP facts. Legacy text extraction remains a fallback for unusual
old filings and test fixtures; it cannot override successfully parsed XBRL.

Once a cached migration completes, its extractor version and completion time are
persisted in the checkpoint. Later batches skip the cached-result scan and begin
at the first pending row. Notebook 17 permits up to 30 batches in one cell and
stops automatically when pending reaches zero or no checkpoint progress occurs.

A partially processed queue is reported as incomplete. Its pending count is
distinct from a refreshed readiness expansion plan, and zero pending rows does
not override the SFT coverage gate. Neither the original 48 accepted rows nor
theoretical label capacity alone constitutes training readiness.
