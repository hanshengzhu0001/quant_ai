# ADR-0017: Immutable decision-only QLoRA baseline

- Status: Accepted
- Date: 2026-09-21

The first SFT experiment is intentionally limited to five-class decisions. The
frozen dataset contains price-derived action labels but no human-verified thesis,
claim citation or rationale targets. It therefore cannot support a claim that we
trained Trading-R1-style reasoning. Prompt targets contain exactly one of
`STRONG_SELL`, `SELL`, `HOLD`, `BUY` or `STRONG_BUY`; weighted returns, label
maturity dates and other future information never enter model inputs.

Before GPU allocation, notebook 18 verifies the readiness-manifest sidecar, source
labels hash, `dataset.jsonl` hash, exact sample-set equality and the bytes of all
1,240 compact artifacts. Parsed compact facts must exactly equal the JSONL inputs,
match ticker/decision time and contain no post-decision facts. Preparation writes
new immutable train, validation and test files plus their hashes and distributions.

The baseline uses the public Qwen2.5-7B-Instruct model resolved to a concrete Hub
commit. One A100 runs four-bit NF4 QLoRA with BF16 compute, double quantization,
all-linear LoRA, completion-only loss and seed 3407. The run stores the resolved
base revision, repository revision, preparation hash, tokenizer, adapter,
configuration, checkpoints, trainer history and loss curve. Interrupted training
may resume only from the same run directory.

Training code loads train and validation records only. The frozen test file is
opened only after a training-completion marker exists and its hash is checked
again. Both the unadapted base model and active adapter are scored on the same
test records using a normalized distribution over the conditional likelihood of
the five exact labels. Reports include macro-F1, balanced accuracy, confusion
matrix, multiclass Brier score, log loss and expected calibration error, with
per-sample probabilities retained for audit.

This baseline answers whether supervised decision labels add value over the base
instruct model. Any later thesis/citation training requires a separately governed,
verified supervision dataset and a new protocol; it may not reuse price labels as
synthetic reasoning truth.
