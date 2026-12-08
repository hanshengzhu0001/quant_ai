"""Frozen pre-2024 counterfactual strategy-selection probe for ADR 0064."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant_ai import portfolio
from quant_ai.model_desk import COSTS, load_snapshot, model_targets, persist, signals

FEATURES = ["trend", "pullback", "trend_net_63", "pullback_net_63"]
BOUNDARY = "2024-01-01"


def training_rows(prices, targets):
    # At Friday close the new target first participates at next session open.
    opens = prices.set_index("Date").Open
    entry = opens.shift(-1).reindex(targets.index)
    end = opens.index.to_series().shift(-1).reindex(targets.index).shift(-1)
    spread = (targets.trend - targets.pullback) * (entry.shift(-1) / entry - 1)
    known = end.notna() & end.lt(BOUNDARY) & spread.notna() & spread.ne(0)
    return targets.loc[known, FEATURES].assign(trend_won=spread[known].gt(0), label_end=end[known])


def paired_interval(candidate, control):
    """Paired circular 8-week blocks of net log-return differences, annualized pp."""
    differences = (np.log(candidate).diff() - np.log(control).diff()).dropna().to_numpy()
    rng = np.random.default_rng(42)
    n = len(differences)
    starts = rng.integers(n, size=(5000, (n + 7) // 8))
    indices = ((starts[..., None] + np.arange(8)) % n).reshape(5000, -1)[:, :n]
    return (np.quantile(differences[indices].mean(axis=1), [0.025, 0.975]) * 5200).tolist()


def run():
    prices, source = load_snapshot()
    targets = model_targets(prices)
    train = training_rows(prices, targets)
    router = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
    router.fit(train[FEATURES], train.trend_won)
    evaluation = targets.loc[BOUNDARY:].copy()
    p = router.predict_proba(evaluation[FEATURES])[:, 1]
    weights = np.where(p > 0.5, 0.6, np.where(p < 0.5, 0.4, 0.5))
    evaluation["router"] = weights * evaluation.trend + (1 - weights) * evaluation.pullback
    evaluation["constant_tilt"] = 0.6 * evaluation.trend + 0.4 * evaluation.pullback
    frame = prices.loc[prices.Date >= BOUNDARY]
    report = dict(
        snapshot=source,
        train_weeks=len(train),
        last_label_end=train.label_end.max(),
        evaluated=len(evaluation),
        disagreements=int(evaluation.trend.ne(evaluation.pullback).sum()),
        independent=False,
        methods={},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    nav = {}
    for method in ("equal", "adaptive", "constant_tilt", "router"):
        book = portfolio.simulate(frame, signals(evaluation[method]), **COSTS)
        ledger = pd.DataFrame(book["ledger"]).set_index("date")
        nav[method] = ledger.nav.reindex(evaluation.index)
        report["methods"][method] = dict(
            **book["metrics"], mean_exposure=float((ledger.market_value / ledger.nav).mean())
        )
    report["router_minus_equal_annual_log_pp_ci"] = paired_interval(nav["router"], nav["equal"])
    report["decisions"] = (
        evaluation.assign(trend_win_probability=p, trend_weight_router=weights)
        .rename_axis("decision_date")
        .reset_index()
        .to_dict("records")
    )
    return report


if __name__ == "__main__":
    result = run()
    out = Path("artifacts/model_desk/router_study_v1/report.json")
    persist(out, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({k: v for k, v in result.items() if k != "decisions"}, indent=2))
