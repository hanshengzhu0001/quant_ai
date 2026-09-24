# ADR-0024: Numerical loss normalization and one-factor LR comparison

- Status: Accepted
- Date: 2026-09-23

Notebook 22 heads memorized the 25 training examples; notebook 23's trained adapter
had nonzero head/LoRA updates and exact serialization parity on five examples.
Neither result explains notebook 21's fresh-model, 25-example Trainer failure.
The previous warmup-plus-lower-LR proposal changed several factors and is replaced
by a single-factor comparison.

Notebook 24 first runs a CPU numerical control in the installed Transformers
environment: a tiny model, deterministic order, two SGD steps, accumulation 1 and
16, compared to explicit full-window mean CE. Capture actual pre-step gradients
and final parameters; disable clipping and scheduler decay. Test stock Trainer
with a kwargs-accepting mean-loss model as well as explicit classification CE.
Stock failure demonstrates a normalization-contract hazard in this environment,
not proof that historical Qwen/PEFT used that exact path. In particular, notebook
21 used accumulation 1, so a 16-fold scaling error cannot explain its failure.

The explicit classification Trainer computes FP32 mean CE and sets
`model_accepts_loss_kwargs=False`. This tells Trainer to perform accumulation
normalization. GPU work is blocked unless numerical gradient/update equivalence
passes. This contract assumes equal-sized microbatches.

On A100, save one fresh LoRA/head initialization and reload it for both arms.
Use the exact 25 sample IDs in notebook 21's manifest. Require equal adapter state
hashes and identical initial eval logits. Only LR differs: 2e-4 versus 2e-5.
Both arms use 300 AdamW steps, constant schedule, no warmup, no weight decay,
dropout zero, sequential repeated order, batch 1, accumulation 1, seed 3407,
and explicit non-reentrant checkpointing. This is a controlled experiment, not
an exact replay of notebook 21's shuffled/decaying Trainer schedule.

Report before/after CE, accuracy and periodic evaluations on those training
examples. Save each arm separately and preserve old runs. Passing means at least
90% accuracy and a 75% reduction in CE. No validation/test data are loaded, and
no full training is launched. A fitting success motivates a bounded development
evaluation; failing both arms motivates further conditioning/head investigation.
Drive cleanup remains deferred until the diagnostic artifacts and necessary
initialization/checkpoint dependencies have been inventoried.
