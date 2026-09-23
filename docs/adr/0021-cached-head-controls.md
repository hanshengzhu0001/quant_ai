# ADR-0021: Cached head controls after failed mini-overfit

- Status: Accepted
- Date: 2026-09-23

Notebook 21 found weak training fit (balanced accuracy 0.266) and only 32%
accuracy on its balanced 25-example training control after 300 optimizer steps.
The fixed-batch CE and pooling comparison passed for the inspected examples.
These results motivate optimization checks but do not identify a specific bug.

The last-token frozen probe reached validation macro-F1 0.269 and balanced
accuracy 0.267, with log loss 1.800 versus the prior's 1.441. The masked-mean
probe had macro-F1 0.230 and log loss 4.580. Classification and probability
quality must be reported separately. Class-balanced fitting changes the
objective, so poor log loss alone must not erase the classification observation.

Notebook 22 runs on CPU using the explicitly selected notebook 21 cache.
It verifies prepared train/validation hashes, checks shapes, finite values and
conflicting duplicate embeddings, and fits a fresh FP32 linear head on the same
25 train records. The explicit full-batch loop records CE, pre-clipping gradient
norms and parameter deltas. It uses seed 3407, Adam 1e-3, 2000 steps, and no
gradient accumulation. It is a memorization control, not generalization evidence.

Then it reports all fixed C values (0.001, 0.01, 0.1, 1.0), both pooling methods,
and both unweighted and balanced Logistic objectives. Scaling uses train only.
There is no validation-fitted temperature or new holdout. Validation remains
reused development data. Each run has a separate immutable artifact directory.

Legacy embedding caches do not carry sample IDs. Pinning their diagnostic run,
checking shapes and hashing the files does not independently verify their row
order; that limitation is recorded rather than retroactively claiming provenance.

A passing cached head motivates a live adapter gradient/optimizer-membership/
parameter-update audit and save/reload logit-parity check. It does not verify
LoRA gradients itself or automatically authorize full retraining. A failing
head routes investigation to representation collisions, ordering and fitting.
Only after these checks should a bounded head-warmup/lower-LR experiment proceed.
