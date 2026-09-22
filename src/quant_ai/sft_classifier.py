"""Utilities for the balanced five-class sequence-classification baseline."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from quant_ai.sft_dataset import DECISION_LABELS
from quant_ai.sft_metrics import classification_metrics

LABEL_TO_ID = {label: index for index, label in enumerate(DECISION_LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


def label_distribution(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(record["completion"][0]["content"] for record in records)
    return {label: counts[label] for label in DECISION_LABELS}


def distribution_slices(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_ticker: dict[str, Counter[str]] = defaultdict(Counter)
    by_month: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        label = record["completion"][0]["content"]
        ticker = record["metadata"]["ticker"]
        month = datetime.fromisoformat(record["metadata"]["decision_time"]).strftime("%Y-%m")
        by_ticker[ticker][label] += 1
        by_month[month][label] += 1

    def complete(values: Counter[str]) -> dict[str, int]:
        return {label: values[label] for label in DECISION_LABELS}

    return {
        "overall": label_distribution(records),
        "by_ticker": {key: complete(value) for key, value in sorted(by_ticker.items())},
        "by_month": {key: complete(value) for key, value in sorted(by_month.items())},
    }


def balanced_oversample(
    records: list[dict[str, Any]], *, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically oversample each class to the largest class count."""
    grouped: dict[str, list[dict[str, Any]]] = {label: [] for label in DECISION_LABELS}
    for record in records:
        label = record["completion"][0]["content"]
        if label not in grouped:
            raise ValueError(f"Unknown decision label: {label}")
        grouped[label].append(record)
    missing = [label for label, rows in grouped.items() if not rows]
    if missing:
        raise ValueError(f"Cannot balance missing classes: {missing}")
    target = max(len(rows) for rows in grouped.values())
    randomizer = random.Random(seed)
    balanced: list[dict[str, Any]] = []
    additions: Counter[str] = Counter()
    for label in DECISION_LABELS:
        rows = sorted(grouped[label], key=lambda row: row["sample_id"])
        balanced.extend(rows)
        for _ in range(target - len(rows)):
            balanced.append(randomizer.choice(rows))
            additions[label] += 1
    randomizer.shuffle(balanced)
    return balanced, {
        "seed": seed,
        "target_per_class": target,
        "original": {label: len(grouped[label]) for label in DECISION_LABELS},
        "added": {label: additions[label] for label in DECISION_LABELS},
        "balanced": {label: target for label in DECISION_LABELS},
        "total": len(balanced),
    }


def classifier_text(tokenizer: Any, record: dict[str, Any]) -> str:
    """Render the evidence prompt without an assistant generation prefix."""
    return tokenizer.apply_chat_template(
        record["prompt"], tokenize=False, add_generation_prompt=False
    )


def classifier_metrics(logits: Any, targets: Any) -> dict[str, Any]:
    """Convert classifier logits into the shared five-class metric contract."""
    import numpy as np

    values = np.asarray(logits, dtype=float)
    values -= values.max(axis=1, keepdims=True)
    probabilities = np.exp(values)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    target_labels = [ID_TO_LABEL[int(value)] for value in targets]
    probability_rows = [
        {label: float(row[index]) for index, label in enumerate(DECISION_LABELS)}
        for row in probabilities
    ]
    metrics = classification_metrics(target_labels, probability_rows)
    # Slice diagnostics need the labels in exactly the order used to score logits.
    # Keep this on the classifier wrapper rather than the generic metrics contract.
    metrics["targets"] = target_labels
    return metrics


def validation_gate(
    metrics: dict[str, Any], *, prior_log_loss: float, baseline_macro_f1: float
) -> dict[str, Any]:
    predictions = metrics["predictions"]
    counts = Counter(predictions)
    total = len(predictions)
    checks = {
        "predicts_at_least_three_classes": len(counts) >= 3,
        "largest_class_fraction_at_most_0_80": max(counts.values()) / total <= 0.8,
        "balanced_accuracy_above_single_class": metrics["balanced_accuracy"] > 0.2,
        "macro_f1_beats_simple_baseline": metrics["macro_f1"] > baseline_macro_f1,
        "log_loss_beats_empirical_prior": metrics["log_loss"] < prior_log_loss,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "prediction_distribution": {
            label: counts[label] for label in DECISION_LABELS
        },
        "thresholds": {
            "prior_log_loss": prior_log_loss,
            "baseline_macro_f1": baseline_macro_f1,
        },
    }
