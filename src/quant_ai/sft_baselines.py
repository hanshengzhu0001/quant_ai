"""Leakage-safe non-LLM baselines for the decision-only dataset."""

from __future__ import annotations

import math
from collections import Counter
from datetime import date
from typing import Any

from quant_ai.sft_dataset import DECISION_LABELS
from quant_ai.sft_metrics import classification_metrics


def _features(row: dict[str, Any]) -> dict[str, float]:
    decision = date.fromisoformat(row["input"]["decision_time"][:10])
    result: dict[str, float] = {f"ticker={row['input']['ticker']}": 1.0}
    for fact in row["input"]["facts"]:
        if fact.get("value") is not None:
            result[f"value:{fact['fact_id']}"] = float(fact["value"])
        age = (decision - date.fromisoformat(fact["as_of"])).days
        result[f"age:{fact['fact_id']}"] = float(age)
    month_angle = 2 * math.pi * decision.month / 12
    result["calendar:month_sin"] = math.sin(month_angle)
    result["calendar:month_cos"] = math.cos(month_angle)
    return result


def _constant_rows(probabilities: dict[str, float], count: int) -> list[dict[str, float]]:
    return [dict(probabilities) for _ in range(count)]


def evaluate_simple_baselines(
    train_rows: list[dict[str, Any]], evaluation_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate majority, empirical-prior and numeric logistic baselines."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    targets = [row["target"]["action"] for row in evaluation_rows]
    train_targets = [row["target"]["action"] for row in train_rows]
    counts = Counter(train_targets)
    majority = max(
        DECISION_LABELS,
        key=lambda label: (counts[label], -DECISION_LABELS.index(label)),
    )
    majority_probabilities = {
        label: float(label == majority) for label in DECISION_LABELS
    }
    total = len(train_targets)
    prior_probabilities = {label: counts[label] / total for label in DECISION_LABELS}

    pipeline = make_pipeline(
        DictVectorizer(sparse=True),
        StandardScaler(with_mean=False),
        LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="liblinear",
            tol=1e-4,
            random_state=3407,
        ),
    )
    pipeline.fit([_features(row) for row in train_rows], train_targets)
    raw = pipeline.predict_proba([_features(row) for row in evaluation_rows])
    fitted_classifier = pipeline[-1]
    classes = list(pipeline.classes_)
    numeric_probabilities = [
        {
            label: float(values[classes.index(label)]) if label in classes else 0.0
            for label in DECISION_LABELS
        }
        for values in raw
    ]
    return {
        "train_distribution": {label: counts[label] for label in DECISION_LABELS},
        "majority_class": majority,
        "majority": classification_metrics(
            targets, _constant_rows(majority_probabilities, len(targets))
        ),
        "empirical_class_prior": classification_metrics(
            targets, _constant_rows(prior_probabilities, len(targets))
        ),
        "numeric_logistic_balanced": classification_metrics(targets, numeric_probabilities),
        "numeric_feature_policy": (
            "Ticker, numeric compact-fact values, per-fact age, and calendar month; "
            "train split only."
        ),
        "numeric_optimizer": {
            "solver": fitted_classifier.solver,
            "iterations_by_class": [int(value) for value in fitted_classifier.n_iter_],
            "max_iter": fitted_classifier.max_iter,
            "converged": bool((fitted_classifier.n_iter_ < fitted_classifier.max_iter).all()),
        },
    }
