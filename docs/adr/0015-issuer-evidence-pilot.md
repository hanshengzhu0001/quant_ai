# ADR-0015: Bounded issuer evidence pilot

- Status: Accepted
- Date: 2026-09-21

Notebook 16 probes AAPL/MSFT/NVDA on two diagnostic dates each, using CPU and
SEC/FRED/Yahoo only. Generic annual/quarterly XBRL extraction reads consolidated
revenue, earnings, EPS, gross profit/margin and operating income. Annual contexts
must span 350–380 days; quarterly contexts must span 70–105 days. MSFT and NVDA
coverage requires consolidated metrics, not Apple's product topics. These are
basic issuer profiles, not verified business-segment or management-guidance coverage.

The pilot snapshots submission discovery once per run and shares the existing raw
filing/FRED cache across its dates. Market downloads still occur per date at this
six-date scale. A production bulk market snapshot materializer remains future work.
Each date writes a checkpoint. Successful or blocked artifacts with unchanged
hashes are reused on resume; failed dates are retried. No expansion to thousands
of dates is implemented or scheduled by this pilot.

Pilot evidence is isolated inside its run directory. Notebook 16 optionally joins
it to existing labels for diagnostic readiness only. Original split boundaries
and price interval remain unchanged; the validation-capacity shortfall remains.
Known historical outcomes do not become an untouched holdout through rebuilding.
SPY is explicitly unsupported until an ETF historical holdings/NAV profile exists.
The main collection capability defaults remain AAPL-only pending live pilot review.

No Gemini invocation, SFT, explanation synthesis or A100 allocation occurs. A
decision-only SFT dataset remains distinct from verified thesis supervision.
