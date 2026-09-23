# ADR-0023: Measure the live adapter update path

- Status: Accepted
- Date: 2026-09-23

The failed 25-example memorization test remains unresolved. CPU cached-head
controls isolate representation/head fitting, but do not verify live transformer
gradients or serialization. Notebook 23 adds that bounded diagnostic.

Load a disposable trainable copy of the saved best adapter after k-bit preparation.
Verify original train-file hashes and select one train example from each class.
Run five AdamW steps at a fixed diagnostic LR 2e-5, explicitly accumulating FP32
mean cross-entropy over five equal microbatches. Report optimizer membership,
per-group missing/nonfinite gradients, pre-clipping norms and actual weight deltas
for score, LoRA-A and LoRA-B. Abort on nonfinite gradients before an update.
An initial zero LoRA-A gradient with zero LoRA-B is not itself a fault.

Save the diagnostic adapter separately. Reload it under the same quantization and
k-bit preparation, and compare eval logits on the same examples with preregistered
atol 0.02 / rtol 0.01. Check that original adapter file hashes are unchanged.
Each step is checkpointed as a JSON report; interrupted runs can be inspected but
are not presented as completed diagnostics.

Neither successful updates nor serialization parity prove memorization or useful
prediction. A passing notebook 22 head plus passing live checks motivates a bounded
head-warmup/memorization comparison; a failure requires investigating the recorded
group or reload discrepancy first. No validation or test examples are used here,
and no new full SFT run is started automatically. Remote A100 results must be
collected before claiming that the original training issue has been fixed.
