# ADR-0019: Balanced five-class sequence-classification baseline

- Status: Accepted
- Date: 2026-09-21

The v1 conversational SFT objective spends most supervised tokens on shared chat
terminators and uses labels ranging from one to four tokens. Its low completion loss
therefore did not establish that the model learned the decision class. Protocol v2
uses `Qwen2ForSequenceClassification` with five logits. A QLoRA transformer adapter
and the classification head are trained together; each record contributes exactly
one cross-entropy target.

Training records are deterministically oversampled with seed 3407 until every class
matches the largest training class. The original validation distribution is retained.
Distribution reports cover ticker and calendar month so that balancing cannot conceal
temporal or issuer shifts. Inputs and the prepared-manifest hash remain identical to
v1, and prompts must fit the frozen 4096-token limit.

Checkpoints are selected by validation macro-F1 with early stopping. Promotion
requires all of the following: at least three predicted classes, no class above 80%
of validation predictions, balanced accuracy above 0.20, macro-F1 above all simple
baselines, and log loss below the empirical training-class prior. Accuracy alone
cannot promote a model.

Notebook 20 saves the tokenizer, QLoRA adapter, classification head, checkpoints,
configuration, balance manifest, split distributions, validation probabilities,
loss curve and gate result. It never loads the consumed v1 test split. Passing the
validation gate freezes the method but does not establish out-of-sample performance;
a later date range must supply a new untouched holdout before a final claim.
