"""Deterministic walk-forward labels, baselines, splits, and metrics."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quant_ai.evaluation import _normalize_frame
from quant_ai.provenance import write_json_atomic

ACTIONS = ("BUY", "HOLD", "SELL")
EXPOSURE = {"BUY": 1.0, "HOLD": 0.0, "SELL": -1.0}


def _rsi(close, periods: int = 14) -> float:
    changes = close.diff().dropna().tail(periods)
    gains = changes.clip(lower=0).mean()
    losses = -changes.clip(upper=0).mean()
    if losses == 0:
        return 100.0
    return float(100 - 100 / (1 + gains / losses))


def build_labeled_samples(
    asset_frame,
    benchmark_frame,
    *,
    ticker: str,
    cadence_sessions: int = 5,
    horizon_sessions: int = 7,
    diagnostics: tuple[int, ...] = (3, 7, 15),
    round_trip_cost_bps: float = 10.0,
) -> list[dict[str, Any]]:
    """Build point-in-time labels using close-at-decision and next-open execution."""
    if cadence_sessions < 1:
        raise ValueError("cadence_sessions must be positive")
    asset = _normalize_frame(asset_frame).reset_index(drop=True)
    benchmark = _normalize_frame(benchmark_frame).set_index("Date")
    maximum_horizon = max(diagnostics)
    samples: list[dict[str, Any]] = []
    for decision_index in range(50, len(asset) - maximum_horizon, cadence_sessions):
        decision = asset.iloc[decision_index]
        execution_index = decision_index + 1
        execution = asset.iloc[execution_index]
        history = asset.iloc[: decision_index + 1]
        daily_vol = float(history["Close"].pct_change().tail(20).std(ddof=1))
        if not math.isfinite(daily_vol):
            continue
        threshold = max(round_trip_cost_bps / 10_000, 0.5 * daily_vol * math.sqrt(7))
        execution_open = float(execution["Open"])
        outcomes: dict[str, Any] = {}
        complete = True
        for horizon in diagnostics:
            exit_row = asset.iloc[execution_index + horizon - 1]
            entry_date = execution["Date"]
            exit_date = exit_row["Date"]
            if entry_date not in benchmark.index or exit_date not in benchmark.index:
                complete = False
                break
            benchmark_entry = benchmark.loc[entry_date]
            benchmark_exit = benchmark.loc[exit_date]
            asset_return = float(exit_row["Close"] / execution_open - 1)
            benchmark_return = float(
                benchmark_exit["Close"] / benchmark_entry["Open"] - 1
            )
            path = asset.iloc[execution_index : execution_index + horizon]
            outcomes[str(horizon)] = {
                "exit_date": exit_date.date().isoformat(),
                "exit_close": round(float(exit_row["Close"]), 6),
                "asset_return": round(asset_return, 8),
                "benchmark_return": round(benchmark_return, 8),
                "alpha": round(asset_return - benchmark_return, 8),
                "max_adverse_move": round(float(path["Low"].min() / execution_open - 1), 8),
                "max_favorable_move": round(float(path["High"].max() / execution_open - 1), 8),
            }
        if not complete:
            continue
        realized = outcomes[str(horizon_sessions)]["asset_return"]
        label = "BUY" if realized > threshold else "SELL" if realized < -threshold else "HOLD"
        close = float(decision["Close"])
        momentum_return = close / float(history.iloc[-21]["Close"]) - 1
        momentum = (
            "BUY"
            if momentum_return > threshold
            else "SELL"
            if momentum_return < -threshold
            else "HOLD"
        )
        sma50 = float(history["Close"].tail(50).mean())
        rsi14 = _rsi(history["Close"])
        if close > sma50 and rsi14 < 70:
            technical = "BUY"
        elif close < sma50 and rsi14 > 30:
            technical = "SELL"
        else:
            technical = "HOLD"
        samples.append(
            {
                "ticker": ticker,
                "decision_date": decision["Date"].date().isoformat(),
                "decision_session_index": decision_index,
                "execution_date": execution["Date"].date().isoformat(),
                "execution_open": round(execution_open, 6),
                "execution_session_index": execution_index,
                "exit_session_index": execution_index + horizon_sessions - 1,
                "neutral_threshold_7d": round(threshold, 8),
                "realized_label_7d": label,
                "outcomes": outcomes,
                "baselines": {
                    "always_hold": "HOLD",
                    "momentum_20d": momentum,
                    "sma50_rsi14": technical,
                    "always_buy_7d": "BUY",
                },
                "features": {
                    "close": round(close, 6),
                    "momentum_20d": round(momentum_return, 8),
                    "sma50": round(sma50, 6),
                    "rsi14": round(rsi14, 6),
                    "daily_volatility_20d": round(daily_vol, 8),
                },
            }
        )
    return samples


def walk_forward_folds(
    samples: list[dict[str, Any]],
    *,
    minimum_train: int = 24,
    validation_size: int = 6,
    test_size: int = 6,
    step_size: int = 6,
    embargo_sessions: int = 15,
) -> list[dict[str, Any]]:
    """Create expanding-window folds with label purge and session embargo."""
    ordered = sorted(samples, key=lambda item: item["decision_session_index"])
    folds: list[dict[str, Any]] = []
    test_start = minimum_train + validation_size
    while test_start + test_size <= len(ordered):
        test = ordered[test_start : test_start + test_size]
        test_cutoff = test[0]["decision_session_index"] - embargo_sessions
        validation_candidates = ordered[:test_start]
        validation = [
            row
            for row in validation_candidates
            if row["exit_session_index"] < test_cutoff
        ][-validation_size:]
        if len(validation) < validation_size:
            test_start += step_size
            continue
        validation_cutoff = validation[0]["decision_session_index"] - embargo_sessions
        train = [
            row
            for row in ordered[:test_start]
            if row["exit_session_index"] < validation_cutoff
        ]
        if len(train) < minimum_train:
            test_start += step_size
            continue
        folds.append(
            {
                "fold": len(folds) + 1,
                "train_dates": [row["decision_date"] for row in train],
                "validation_dates": [row["decision_date"] for row in validation],
                "test_dates": [row["decision_date"] for row in test],
            }
        )
        test_start += step_size
    return folds


def _maximum_drawdown(returns: Iterable[float]) -> float:
    wealth = peak = 1.0
    maximum = 0.0
    for value in returns:
        wealth *= 1 + value
        peak = max(peak, wealth)
        maximum = min(maximum, wealth / peak - 1)
    return maximum


def score_predictions(
    rows: list[dict[str, Any]], *, round_trip_cost_bps: float = 10.0
) -> dict[str, Any]:
    """Score three-class predictions and their non-overlapping trade returns."""
    if not rows:
        raise ValueError("at least one prediction is required")
    confusion = {actual: {predicted: 0 for predicted in ACTIONS} for actual in ACTIONS}
    recalls: list[float] = []
    strategy_returns: list[float] = []
    alphas: list[float] = []
    confidence_pairs: list[tuple[float, float]] = []
    multiclass_briers: list[float] = []
    multiclass_log_losses: list[float] = []
    high_confidence_hold_errors = 0
    cost = round_trip_cost_bps / 10_000
    for row in sorted(rows, key=lambda item: item["decision_date"]):
        actual = row["realized_label_7d"]
        predicted = row["predicted_action"]
        confusion[actual][predicted] += 1
        correct = float(actual == predicted)
        confidence = float(row.get("confidence", 1.0))
        confidence_pairs.append((confidence, correct))
        raw_probabilities = row.get("action_probabilities")
        if raw_probabilities:
            probabilities = {
                str(label).upper(): float(probability)
                for label, probability in raw_probabilities.items()
            }
            if set(probabilities) != set(ACTIONS):
                raise ValueError("action_probabilities must contain BUY, HOLD, and SELL")
            multiclass_briers.append(
                sum(
                    (probability - (1.0 if label == actual else 0.0)) ** 2
                    for label, probability in probabilities.items()
                )
            )
            multiclass_log_losses.append(-math.log(max(probabilities[actual], 1e-15)))
        exposure = float(row.get("target_exposure_fraction", EXPOSURE[predicted]))
        asset_return = float(row["asset_return_7d"])
        benchmark_return = float(row["benchmark_return_7d"])
        net_return = float(
            row.get(
                "net_strategy_return_7d",
                exposure * asset_return - cost * abs(exposure),
            )
        )
        strategy_returns.append(net_return)
        alphas.append(net_return - exposure * benchmark_return)
        if predicted == "HOLD" and confidence >= 0.7 and actual != "HOLD":
            high_confidence_hold_errors += 1
    for actual in ACTIONS:
        support = sum(confusion[actual].values())
        if support:
            recalls.append(confusion[actual][actual] / support)
    accuracy = sum(confusion[action][action] for action in ACTIONS) / len(rows)
    brier = sum((confidence - correct) ** 2 for confidence, correct in confidence_pairs) / len(rows)
    ece = 0.0
    for lower in (0.0, 0.2, 0.4, 0.6, 0.8):
        bucket = [
            (c, y)
            for c, y in confidence_pairs
            if lower <= c < lower + 0.2 or (lower == 0.8 and c == 1.0)
        ]
        if bucket:
            ece += len(bucket) / len(rows) * abs(
                sum(c for c, _ in bucket) / len(bucket) - sum(y for _, y in bucket) / len(bucket)
            )
    return {
        "count": len(rows),
        "class_support": dict(Counter(row["realized_label_7d"] for row in rows)),
        "confusion_matrix": confusion,
        "accuracy": round(accuracy, 8),
        "balanced_accuracy": round(sum(recalls) / len(recalls), 8),
        "binary_confidence_brier": round(brier, 8),
        "confidence_ece_5bin": round(ece, 8),
        "multiclass_brier": (
            round(sum(multiclass_briers) / len(multiclass_briers), 8)
            if multiclass_briers
            else None
        ),
        "multiclass_log_loss": (
            round(sum(multiclass_log_losses) / len(multiclass_log_losses), 8)
            if multiclass_log_losses
            else None
        ),
        "mean_net_strategy_return": round(sum(strategy_returns) / len(rows), 8),
        "cumulative_net_strategy_return": round(math.prod(1 + r for r in strategy_returns) - 1, 8),
        "maximum_drawdown": round(_maximum_drawdown(strategy_returns), 8),
        "mean_exposure_adjusted_alpha": round(sum(alphas) / len(rows), 8),
        "high_confidence_hold_errors": high_confidence_hold_errors,
        "notes": [
            "Brier/ECE treat stated confidence as confidence that the selected class is correct.",
            "Multiclass Brier/log-loss are reported when full class probabilities are available.",
            "Portfolio statistics require non-overlapping evaluation rows; use fold test dates.",
        ],
    }


def baseline_reports(samples: list[dict[str, Any]]) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    non_overlapping: list[dict[str, Any]] = []
    previous_exit = -1
    for sample in sorted(samples, key=lambda row: row["execution_session_index"]):
        if sample["execution_session_index"] > previous_exit:
            non_overlapping.append(sample)
            previous_exit = sample["exit_session_index"]
    for baseline in ("always_hold", "momentum_20d", "sma50_rsi14", "always_buy_7d"):
        rows = [
            {
                "decision_date": sample["decision_date"],
                "realized_label_7d": sample["realized_label_7d"],
                "predicted_action": sample["baselines"][baseline],
                "confidence": 1.0,
                "asset_return_7d": sample["outcomes"]["7"]["asset_return"],
                "benchmark_return_7d": sample["outcomes"]["7"]["benchmark_return"],
            }
            for sample in non_overlapping
        ]
        reports[baseline] = score_predictions(rows)
        reports[baseline]["sample_policy"] = "chronological_non_overlapping_7d_windows"
    return reports


def buy_and_hold_period_report(
    samples: list[dict[str, Any]], asset_frame, *, round_trip_cost_bps: float = 10.0
) -> dict[str, Any] | None:
    """Measure one continuous long position, paying the round-trip cost once."""
    if not samples:
        return None
    ordered = sorted(samples, key=lambda row: row["execution_session_index"])
    entry = ordered[0]
    exit_sample = ordered[-1]
    entry_price = float(entry["execution_open"])
    exit_price = float(exit_sample["outcomes"]["7"]["exit_close"])
    frame = _normalize_frame(asset_frame)
    start = entry["execution_date"]
    end = exit_sample["outcomes"]["7"]["exit_date"]
    path = frame[
        (frame["Date"] >= start) & (frame["Date"] <= end)
    ]["Close"].astype(float)
    equity_returns = (path / entry_price - 1).tolist()
    running_peak = -math.inf
    maximum_drawdown = 0.0
    for value in equity_returns:
        equity = 1 + value
        running_peak = max(running_peak, equity)
        maximum_drawdown = min(maximum_drawdown, equity / running_peak - 1)
    cost = round_trip_cost_bps / 10_000
    return {
        "entry_date": start,
        "exit_date": end,
        "round_trip_cost_bps": round_trip_cost_bps,
        "net_return": round(exit_price / entry_price - 1 - cost, 8),
        "maximum_drawdown": round(maximum_drawdown, 8),
        "policy": "one_continuous_long_position",
    }


def find_cached_predictions(
    samples: list[dict[str, Any]],
    artifact_root: Path,
    *,
    minimum_protocol_version: int = 2,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Join successful grounded artifacts to labels without making API calls."""
    by_key = {(row["ticker"], row["decision_date"]): row for row in samples}
    predictions: dict[tuple[str, str], dict[str, Any]] = {}
    for workflow_path in artifact_root.glob("**/grounded_workflow*.json"):
        compact_path = workflow_path.with_name("evidence_compact.json")
        if not compact_path.exists():
            continue
        try:
            workflow = json.loads(workflow_path.read_text())
            compact = json.loads(compact_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if workflow.get("status") != "succeeded" or not workflow.get("decision"):
            continue
        if int(workflow.get("protocol_version", 1)) < minimum_protocol_version:
            continue
        decision_date = datetime.fromisoformat(compact["decision_time"]).date().isoformat()
        key = (compact["ticker"], decision_date)
        sample = by_key.get(key)
        if sample is None:
            continue
        decision = workflow["decision"]
        predictions[key] = {
            "ticker": key[0],
            "decision_date": key[1],
            "predicted_action": decision["action"],
            "confidence": decision["confidence"],
            "realized_label_7d": sample["realized_label_7d"],
            "asset_return_7d": sample["outcomes"]["7"]["asset_return"],
            "benchmark_return_7d": sample["outcomes"]["7"]["benchmark_return"],
            "workflow_path": str(workflow_path),
            "protocol_version": workflow["protocol_version"],
        }
    missing = [
        row["decision_date"]
        for row in samples
        if (row["ticker"], row["decision_date"]) not in predictions
    ]
    return sorted(predictions.values(), key=lambda row: row["decision_date"]), missing


def build_study(
    *,
    ticker: str,
    benchmark: str,
    start: date,
    end: date,
    cadence_sessions: int,
    output: Path,
    artifact_root: Path | None = None,
) -> Path:
    import yfinance as yf

    if cadence_sessions < 1:
        raise ValueError("cadence_sessions must be positive")

    download_start = start - timedelta(days=120)
    download_end = end + timedelta(days=45)
    kwargs = {
        "start": download_start.isoformat(),
        "end": download_end.isoformat(),
        "auto_adjust": True,
        "progress": False,
        "multi_level_index": False,
    }
    asset = yf.download(ticker, **kwargs)
    benchmark_frame = yf.download(benchmark, **kwargs)
    all_samples = build_labeled_samples(
        asset,
        benchmark_frame,
        ticker=ticker,
        cadence_sessions=1,
    )
    all_samples = [
        row
        for row in all_samples
        if start.isoformat() <= row["decision_date"] <= end.isoformat()
    ]
    samples = all_samples[::cadence_sessions]
    # Preserve any already-paid prediction even when its date falls between the
    # cadence anchors. This never schedules a new paid call.
    if artifact_root:
        existing, _ = find_cached_predictions(all_samples, artifact_root)
        existing_dates = {row["decision_date"] for row in existing}
        selected = {row["decision_date"]: row for row in samples}
        selected.update(
            {
                row["decision_date"]: row
                for row in all_samples
                if row["decision_date"] in existing_dates
            }
        )
        samples = sorted(selected.values(), key=lambda row: row["decision_date"])
    cached, pending = (
        find_cached_predictions(samples, artifact_root) if artifact_root else ([], [])
    )
    artifact = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "benchmark": benchmark,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "cadence_sessions": cadence_sessions,
        "horizon_sessions": 7,
        "execution_rule": "next_trading_session_open",
        "samples": samples,
        "folds": walk_forward_folds(samples),
        "baselines": baseline_reports(samples) if samples else {},
        "buy_and_hold_period": buy_and_hold_period_report(samples, asset),
        "cached_predictions": cached,
        "pending_prediction_dates": pending,
        "cached_prediction_metrics": score_predictions(cached) if cached else None,
        "limitations": [
            "Yahoo adjusted prices are a prototype source and may contain later revisions.",
            "This artifact schedules and labels dates; evidence and Gemini decisions are "
            "separate cached stages.",
        ],
    }
    write_json_atomic(output, artifact)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a deterministic walk-forward study")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cadence-sessions", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path)
    args = parser.parse_args()
    path = build_study(
        ticker=args.ticker,
        benchmark=args.benchmark,
        start=args.start,
        end=args.end,
        cadence_sessions=args.cadence_sessions,
        output=args.output,
        artifact_root=args.artifact_root,
    )
    print(json.dumps(json.loads(path.read_text()), indent=2))


if __name__ == "__main__":
    main()
