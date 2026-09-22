# ADR-0018: Audit complete-answer scoring before retraining

- Status: Accepted
- Date: 2026-09-21

The first decision-only adapter completed training and frozen-test evaluation, but
its predictions concentrated on `STRONG_BUY` and `HOLD`. The v1 evaluator normalized
mean token log-likelihoods for raw label strings and omitted the assistant response
terminator. Since labels have different token lengths, those numbers are not the
probability of the complete answers used during conversational SFT. The v1 metrics
and figure remain immutable diagnostics; they are not silently replaced.

Notebook 19 performs a validation-only audit. For each candidate it derives the
exact assistant continuation from the model's chat template, including its end
marker, sums conditional token log-likelihoods, and normalizes across the five
allowed complete answers. It compares those decisions with the legacy score and
greedy generation. Memory remains bounded by requesting logits only for the short
candidate continuation.

The audit also verifies label tokenization, prompt/completion lengths, 4096-token
truncation, and the number of target tokens retained. It spot-checks training
predictions and reports train-majority, empirical-prior, and balanced multinomial
logistic baselines built from point-in-time numeric compact facts. The logistic
baseline is fit only on the frozen training split.

Retained early, middle, and late adapters are compared only on validation. The
frozen test split is not loaded. If corrected scoring still predicts fewer than
three classes, puts more than 80% of validation samples in one class, or fails to
beat the simple baselines on macro-F1, the next action is to repair the training
objective or sampling using validation. Any improved method requires a new future
holdout for its final performance claim because the original test outcome is now
known.

## Result

All 1,000 training and 120 validation completions were retained without truncation.
Legacy and complete-answer decisions disagreed on all 120 validation records. Exact
complete-answer scoring matched greedy generation, and both predicted `BUY` for all
120 records: balanced accuracy was 0.20 and macro-F1 was 0.106. The best early
checkpoint was step 25; later checkpoints did not improve discrimination. The
empirical training-class prior achieved lower validation log loss than the adapter.
This confirms a real single-class collapse after correcting the scoring defect.
