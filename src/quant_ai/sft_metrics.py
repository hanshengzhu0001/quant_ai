"""Dependency-light metrics for frozen five-class SFT evaluation."""

from __future__ import annotations

import math
from typing import Any

from quant_ai.sft_dataset import DECISION_LABELS


def classification_metrics(
    targets: list[str], probability_rows: list[dict[str, float]], *, bins: int = 10
) -> dict[str, Any]:
    if not targets or len(targets) != len(probability_rows):
        raise ValueError("Targets and probability rows must be non-empty and equally sized")
    if bins < 1:
        raise ValueError("bins must be positive")
    labels = list(DECISION_LABELS)
    confusion = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    predictions: list[str] = []
    confidences: list[float] = []
    correct: list[int] = []
    brier = 0.0
    log_loss = 0.0
    epsilon = 1e-15
    for target, probabilities in zip(targets, probability_rows, strict=True):
        if target not in labels or set(probabilities) != set(labels):
            raise ValueError("Unknown target or incomplete probability distribution")
        values = [float(probabilities[label]) for label in labels]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Probabilities must be finite and non-negative")
        total = sum(values)
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Probabilities must sum to one")
        predicted = labels[max(range(len(labels)), key=values.__getitem__)]
        confidence = max(values)
        predictions.append(predicted)
        confidences.append(confidence)
        correct.append(int(predicted == target))
        confusion[target][predicted] += 1
        brier += sum(
            (probabilities[label] - float(label == target)) ** 2 for label in labels
        )
        log_loss -= math.log(max(epsilon, probabilities[target]))

    recalls: list[float] = []
    f1s: list[float] = []
    for label in labels:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_count = sum(confusion[actual][label] for actual in labels)
        recall = tp / support if support else 0.0
        precision = tp / predicted_count if predicted_count else 0.0
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    ece = 0.0
    calibration_bins = []
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [
            i
            for i, confidence in enumerate(confidences)
            if confidence >= lower
            and (confidence < upper or (index == bins - 1 and confidence <= upper))
        ]
        if not members:
            continue
        mean_confidence = sum(confidences[i] for i in members) / len(members)
        accuracy = sum(correct[i] for i in members) / len(members)
        ece += len(members) / len(targets) * abs(accuracy - mean_confidence)
        calibration_bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(members),
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    return {
        "count": len(targets),
        "labels": labels,
        "confusion_matrix": confusion,
        "accuracy": sum(correct) / len(correct),
        "balanced_accuracy": sum(recalls) / len(labels),
        "macro_f1": sum(f1s) / len(labels),
        "multiclass_brier": brier / len(targets),
        "log_loss": log_loss / len(targets),
        "ece": ece,
        "calibration_bins": calibration_bins,
        "predictions": predictions,
    }
