"""Learnability diagnostics for the decision-only classification experiments."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime
from math import cos, pi, sin
from typing import Any

from quant_ai.sft_dataset import DECISION_LABELS
from quant_ai.sft_metrics import classification_metrics

_CLOSE_PATTERN = re.compile(r"close \$([\d,.]+)", re.I)


def balanced_subset(
    records: list[dict[str, Any]], *, per_class: int = 5
) -> list[dict[str, Any]]:
    """Select deterministic, chronologically spread examples from every class."""
    if per_class < 1:
        raise ValueError("per_class must be positive")
    grouped: dict[str, list[dict[str, Any]]] = {label: [] for label in DECISION_LABELS}
    for record in records:
        grouped[record["completion"][0]["content"]].append(record)
    selected = []
    for label in DECISION_LABELS:
        rows = sorted(grouped[label], key=lambda row: row["sample_id"])
        if len(rows) < per_class:
            raise ValueError(f"Not enough {label} rows for a {per_class}-sample subset")
        indexes = (
            [len(rows) // 2]
            if per_class == 1
            else [
                round(index * (len(rows) - 1) / (per_class - 1))
                for index in range(per_class)
            ]
        )
        selected.extend(rows[index] for index in indexes)
    return sorted(selected, key=lambda row: row["sample_id"])


def market_features(row: dict[str, Any]) -> dict[str, float]:
    """Create cross-ticker comparable market features from compact evidence."""
    market = [fact for fact in row["input"]["facts"] if fact["modality"] == "market"]
    close = None
    for fact in market:
        if fact["fact_id"] == "market.ohlcv.latest":
            match = _CLOSE_PATTERN.search(fact["statement"])
            if match:
                close = float(match.group(1).replace(",", ""))
    result: dict[str, float] = {f"ticker={row['input']['ticker']}": 1.0}
    for fact in market:
        value = fact.get("value")
        if value is None:
            continue
        fact_id = fact["fact_id"]
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if fact_id in {"market.return_5d", "market.return_20d"}:
            result[fact_id] = value / 100
        elif fact_id == "market.rsi.latest":
            result[fact_id] = (value - 50) / 50
        elif close and fact_id.startswith("market."):
            result[f"relative:{fact_id}"] = value / close
            if any(name in fact_id for name in ("sma", "ema", "vwma", "boll")):
                result[f"distance:{fact_id}"] = value / close - 1
    decision = datetime.fromisoformat(row["input"]["decision_time"])
    angle = 2 * pi * (decision.month - 1) / 12
    result["calendar:month_sin"] = sin(angle)
    result["calendar:month_cos"] = cos(angle)
    return result


def _probability_rows(raw: Any, classes: list[str]) -> list[dict[str, float]]:
    return [
        {
            label: float(values[classes.index(label)]) if label in classes else 0.0
            for label in DECISION_LABELS
        }
        for values in raw
    ]


def evaluate_market_baselines(
    train_rows: list[dict[str, Any]], evaluation_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Fit train-only normalized market logistic and random-forest baselines."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train_x = [market_features(row) for row in train_rows]
    evaluation_x = [market_features(row) for row in evaluation_rows]
    train_y = [row["target"]["action"] for row in train_rows]
    evaluation_y = [row["target"]["action"] for row in evaluation_rows]
    models = {
        "market_logistic": make_pipeline(
            DictVectorizer(sparse=False),
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=5000,
                solver="lbfgs",
                random_state=3407,
            ),
        ),
        "market_random_forest": make_pipeline(
            DictVectorizer(sparse=False),
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=400,
                max_depth=6,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=3407,
            ),
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(train_x, train_y)
        classes = list(model[-1].classes_)
        rows = _probability_rows(model.predict_proba(evaluation_x), classes)
        results[name] = classification_metrics(evaluation_y, rows)
    return {
        "feature_policy": (
            "Market facts only; returns and RSI scaled, price indicators normalized by close, "
            "plus ticker and month. All fitting uses train only."
        ),
        "models": results,
    }


def evaluate_embedding_probes(
    train_embeddings: Any,
    train_labels: list[str],
    validation_embeddings: Any,
    validation_labels: list[str],
) -> dict[str, Any]:
    """Fit regularized linear probes on frozen embeddings using train only."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    results = {}
    for regularization in (0.001, 0.01, 0.1, 1.0):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=regularization,
                class_weight="balanced",
                max_iter=5000,
                solver="lbfgs",
                random_state=3407,
            ),
        )
        model.fit(train_embeddings, train_labels)
        classes = list(model[-1].classes_)
        rows = _probability_rows(model.predict_proba(validation_embeddings), classes)
        results[str(regularization)] = classification_metrics(validation_labels, rows)
    best = max(
        results,
        key=lambda key: (results[key]["macro_f1"], -results[key]["log_loss"]),
    )
    return {"selection": "validation macro-F1, then log loss", "best_c": best, "runs": results}


def slice_recall_report(
    records: list[dict[str, Any]], targets: list[str], predictions: list[str]
) -> dict[str, Any]:
    """Report support and per-class recall by ticker and calendar month."""
    groups: dict[str, dict[str, list[int]]] = {
        "ticker": defaultdict(list),
        "month": defaultdict(list),
    }
    for index, record in enumerate(records):
        groups["ticker"][record["metadata"]["ticker"]].append(index)
        month = datetime.fromisoformat(record["metadata"]["decision_time"]).strftime("%Y-%m")
        groups["month"][month].append(index)
    report = {}
    for group_name, values in groups.items():
        report[group_name] = {}
        for key, indexes in sorted(values.items()):
            support = Counter(targets[index] for index in indexes)
            correct = Counter(
                targets[index]
                for index in indexes
                if predictions[index] == targets[index]
            )
            report[group_name][key] = {
                "count": len(indexes),
                "support": {label: support[label] for label in DECISION_LABELS},
                "recall": {
                    label: correct[label] / support[label] if support[label] else None
                    for label in DECISION_LABELS
                },
            }
    return report


def diagnostic_decision(
    *,
    mini_overfit_passed: bool,
    train_metrics: dict[str, Any],
    validation_metrics: dict[str, Any],
    market_probe: dict[str, Any],
    embedding_probe: dict[str, Any],
    baseline_macro_f1: float,
    prior_log_loss: float,
) -> dict[str, Any]:
    """Route the next experiment without claiming that probe failure proves no signal."""
    best_market = max(
        market_probe["models"].items(),
        key=lambda item: (item[1]["macro_f1"], -item[1]["log_loss"]),
    )
    best_embedding_key = embedding_probe["best_c"]
    best_embedding = embedding_probe["runs"][best_embedding_key]
    market_signal = (
        best_market[1]["macro_f1"] > baseline_macro_f1
        and best_market[1]["balanced_accuracy"] > 0.2
        and best_market[1]["log_loss"] < prior_log_loss
    )
    embedding_signal = (
        best_embedding["macro_f1"] > baseline_macro_f1
        and best_embedding["balanced_accuracy"] > 0.2
        and best_embedding["log_loss"] < prior_log_loss
    )
    train_fit = train_metrics["balanced_accuracy"] >= 0.5
    validation_fit = validation_metrics["balanced_accuracy"] > 0.2
    if not mini_overfit_passed:
        conclusion = "training_implementation_or_optimization_failure"
    elif train_fit and not validation_fit:
        conclusion = "overfit_or_temporal_distribution_shift"
    elif (market_signal or embedding_signal) and not train_fit:
        conclusion = "representation_has_signal_but_v2_training_did_not_fit"
    elif not market_signal and not embedding_signal:
        conclusion = "no_stable_signal_found_by_current_probes"
    else:
        conclusion = "signal_found_requires_frozen_low_lr_followup"
    return {
        "conclusion": conclusion,
        "mini_overfit_passed": mini_overfit_passed,
        "train_fit": train_fit,
        "validation_above_single_class": validation_fit,
        "market_signal": market_signal,
        "embedding_signal": embedding_signal,
        "best_market_probe": best_market[0],
        "best_embedding_c": best_embedding_key,
        "limits": (
            "Failure means these frozen probes found no stable signal on this split; "
            "it does not prove the data is inherently unpredictable."
        ),
    }
