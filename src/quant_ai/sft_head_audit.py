"""CPU controls for cached representations, before another transformer training run."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

from quant_ai.sft_classifier import LABEL_TO_ID, classifier_metrics
from quant_ai.sft_diagnostics import balanced_subset


def inspect_features(features, records):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or len(values) != len(records) or not len(values):
        raise ValueError("Embedding shape does not match records")
    if not np.isfinite(values).all():
        raise ValueError("Embeddings contain non-finite values")
    ids = [record["sample_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs")
    groups = defaultdict(list)
    for index, row in enumerate(values):
        groups[hashlib.sha256(row.tobytes()).hexdigest()].append(index)
    collisions = []
    for indexes in groups.values():
        labels = {records[i]["completion"][0]["content"] for i in indexes}
        if len(labels) > 1:
            collisions.append([ids[i] for i in indexes])
    return {
        "shape": list(values.shape),
        "unique_vectors": len(groups),
        "constant_dimensions": int((values.std(axis=0) == 0).sum()),
        "norm_quantiles": np.quantile(np.linalg.norm(values, axis=1), [0, .5, 1]).tolist(),
        "conflicting_duplicate_vectors": collisions,
    }


def head_memorization(features, records, *, steps=2000, seed=3407):
    """Fit only a fresh FP32 linear head on the same 25 balanced train examples.

    Full-batch CE, no Trainer, no accumulation, no class weights, fixed Adam rate.
    Records pre-clip gradients and actual parameter deltas; this is a train control.
    """
    import torch
    from sklearn.preprocessing import StandardScaler

    inspect_features(features, records)
    selected = balanced_subset(records, per_class=5)
    lookup = {row["sample_id"]: i for i, row in enumerate(records)}
    indexes = [lookup[row["sample_id"]] for row in selected]
    x = StandardScaler().fit_transform(np.asarray(features)[indexes]).astype(np.float32)
    y = np.array([LABEL_TO_ID[row["completion"][0]["content"]] for row in selected])
    torch.manual_seed(seed)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    head = torch.nn.Linear(x.shape[1], 5)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    history = []
    for step in range(steps + 1):
        logits = head(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite head loss")
        if step % 25 == 0 or step == steps:
            history.append({"step": step, "ce": float(loss.detach()),
                            "accuracy": float((logits.argmax(-1) == y).float().mean())})
        if step == steps:
            break
        optimizer.zero_grad()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        if not torch.isfinite(gradient_norm):
            raise ValueError("Non-finite head gradient")
        previous = head.weight.detach().clone()
        optimizer.step()
        if step % 25 == 0:
            history[-1]["pre_clip_gradient_norm"] = float(gradient_norm)
            history[-1]["weight_update_norm"] = float((head.weight.detach()-previous).norm())
    final = history[-1]
    return {
        "sample_ids": [row["sample_id"] for row in selected], "seed": seed,
        "steps": steps, "learning_rate": 1e-3, "history": history,
        "passed": final["accuracy"] >= .9 and final["ce"] <= .25 * history[0]["ce"],
        "scope": "Training memorization control; does not measure generalization or LoRA gradients",
    }


def probe_controls(train_x, train_records, validation_x, validation_records):
    """Fixed grid with both original-prior and balanced objectives; train-only scaling."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    inspect_features(train_x, train_records)
    inspect_features(validation_x, validation_records)
    train_y = np.array([LABEL_TO_ID[r["completion"][0]["content"]] for r in train_records])
    val_y = np.array([LABEL_TO_ID[r["completion"][0]["content"]] for r in validation_records])
    if set(train_y) != set(range(5)):
        raise ValueError("Training must contain all five classes")
    runs = {}
    for weight in (None, "balanced"):
        for c in (.001, .01, .1, 1.):
            pipeline = make_pipeline(StandardScaler(), LogisticRegression(
                C=c, class_weight=weight, max_iter=5000, random_state=3407,
            ))
            pipeline.fit(train_x, train_y)
            estimator = pipeline[-1]
            metrics = {}
            for split, x, y in (("train", train_x, train_y),
                                ("validation", validation_x, val_y)):
                probabilities = pipeline.predict_proba(x)
                metrics[split] = classifier_metrics(np.log(probabilities.clip(1e-15)), y)
            runs[f"weight={weight},C={c}"] = {
                **metrics, "converged": bool((estimator.n_iter_ < 5000).all()),
                "iterations": estimator.n_iter_.tolist(),
            }
    return {"runs": runs, "selection": "No promotion; report every fixed candidate"}
