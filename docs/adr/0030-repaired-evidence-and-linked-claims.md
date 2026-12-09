# ADR 0030 — Repair source lineage and claim structure before more inference

Accepted 2026-11-06. No performance guarantee or new model calls.

The imported replay ZIP contains old compacts and price snapshots but no source
evidence bundles or SEC raw payloads. Do not fabricate missing quarterly or event
facts. Notebook 28 recovers all matching Drive candidates plus hash-matched source
bundles and raw payloads. It requires no repo setup or API credentials. Versions
and duplicates are preserved, not automatically resolved based on outcome.

Added a strict local lineage gate: current extractor, evidence coverage, source
hash and identity, source IDs and timestamps, referenced raw hashes. A passing gate
still does not certify exhaustive news/event collection. Quarterly repairs must
be re-extracted separately and manually compared at the historical cutoff.

Added LinkedClaim primitives: exact compact-text quotes, checked two-operand
numeric relations with matching units and dates, and explicitly unverified
hypotheses. Deterministically render checked relations; do not certify unrelated
free prose merely because cited numbers match. Latest OHLC is currently a text
fact, so price-vs-average comparisons remain blocked until a numeric price fact is
extracted from the original market records. No free-text parsing shortcut.

Method settings frozen in configs/repaired_evidence_experiment.json. Input hashes
remain pending recovery; this is not a completed experiment freeze or inference
authorization. Integrating this schema into a new generator is gated on evidence
recovery and a full input review. Prior outputs and raw diagnostic scores remain.

User-dependent next action: run notebook 28 in CPU Colab with mounted Drive and
place its ZIP in the local project. No training, model reruns or new credentials.

## 2026-11-07 compact linked continuation

The full linked smoke schema truncated Feb06 at 8192. Move quote rendering and
price/indicator comparisons to deterministic code. New short-linked schema requests
only 2–4 short hypotheses with fact aliases and a probability distribution; every
claim stores its exact cited compact facts, never labels its predictive link proved.
All facts remain in the prompt, represented as rows without raw provenance IDs.
Original compacts and hashes retain provenance. Missing fields use fixed at-cutoff
category enums after an otherwise complete response requested post-cutoff revisions.
That rejected response is preserved; no silent repair of generated prose.

Feb06 enum smoke passed (2626 output tokens), then the same prompt template/schema
was applied to the other ten dates, no anchor. This is a changed system and evidence
set; do not attribute changes solely to repaired financials. The older successful
Dec20 smoke uses a different schema, so is not reused in this new eleven-date cohort.

## Bounded final continuation (2026-11-07)

Small live chat-completions probes with thinking.disabled, chat_template_kwargs
.enable_thinking=false and enable_thinking=false all returned reasoning tokens.
Do not claim any disables thinking on this proxy. Messages accepted max_tokens=16384
on a small probe, but that alone establishes no maximum model context or budget guarantee.

Final continuation gives each of three incomplete dates one explicit 16384-token
attempt, keeps frozen prompts and schema, and does not resend succeeded dates.
If truncated or invalid, mark terminal_failed with no classification action. The
operational no-new-order response is not a HOLD prediction; report missing coverage
and do not silently score it as one. Auth/rate errors must not lead to retry loops.
Unknown usage after timeouts is not zero. The new bound is not proof that model
answers cannot truncate. Mixed budgets/attempts remain a diagnostic limitation.
