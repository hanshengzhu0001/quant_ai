# ADR-0020: Learnability and optimization audit before retraining

- Status: Accepted
- Date: 2026-09-22

Protocol-v2 predicts several classes but fails its validation balanced-accuracy and
log-loss gates. Its reported training losses are also much larger than validation
loss while gradient accumulation is 16. Those log values cannot be interpreted as
per-example cross-entropy until the installed Trainer's normalization behavior is
recorded. A lower LoRA learning rate is therefore a candidate experiment, not an
assumed repair.

Notebook 21 follows a frozen diagnostic order. First, a fixed batch compares the
model-returned loss with manually computed cross-entropy and compares model logits
with logits from both the last attended and last non-pad positions. This explicitly
tests the `pad_token == eos_token` case. The installed Transformers version, relevant
gradient-accumulation source lines, source hash and raw/scaled log values are saved.

Second, the saved best adapter is evaluated in `eval()` mode on original train,
deterministically balanced train and validation with one metric implementation.
Duplicate balanced rows reuse the original sample logits. Reports retain logits,
confidence, prediction distributions, and per-class recall by ticker and month.

Third, a fresh adapter must try to memorize 25 chronologically spread examples, five
per class, with accumulation disabled. Failure to reach 90% accuracy and reduce log
loss by 75% routes the project back to implementation/optimization debugging.
Passing does not establish generalization.

Only after those checks does the notebook fit train-only market Logistic and random
forest baselines, followed by Logistic probes on cached last-token and masked-mean
embeddings from the frozen base Qwen model. Market prices and indicators are
normalized by contemporaneous close where applicable. Validation selects probe
regularization and is explicitly treated as reused development data.

No branch automatically retrains. Train failure with a useful probe supports a
fine-tuning-path failure but does not uniquely identify the optimizer. Train success
with validation failure supports overfit or temporal shift. Probe failure means only
that the specified probes found no stable signal on this split; it does not prove the
data is inherently unpredictable. A head-warmup versus `2e-5` LoRA comparison may be
run only if the diagnostics support it. The consumed frozen test remains unopened;
a later time-out holdout is created only after the method is frozen.
