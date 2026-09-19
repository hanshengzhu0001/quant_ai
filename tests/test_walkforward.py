import json

import pandas as pd

from quant_ai.walkforward import (
    baseline_reports,
    build_labeled_samples,
    find_cached_predictions,
    score_predictions,
    walk_forward_folds,
)


def price_frame(periods=180, daily_return=0.001):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    closes = [100 * (1 + daily_return) ** index for index in range(periods)]
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": closes,
            "High": [value * 1.01 for value in closes],
            "Low": [value * 0.99 for value in closes],
            "Close": closes,
        }
    )


def test_schedule_uses_next_open_and_future_exit() -> None:
    frame = price_frame()
    samples = build_labeled_samples(frame, frame, ticker="TEST", cadence_sessions=5)
    first = samples[0]
    assert first["decision_session_index"] == 50
    assert first["execution_session_index"] == 51
    assert first["exit_session_index"] == 57
    assert first["outcomes"]["7"]["exit_date"] == frame.iloc[57]["Date"].date().isoformat()
    assert set(first["baselines"]) == {
        "always_hold",
        "momentum_20d",
        "sma50_rsi14",
        "always_buy_7d",
    }


def test_walk_forward_folds_purge_and_embargo() -> None:
    samples = build_labeled_samples(
        price_frame(periods=300),
        price_frame(periods=300),
        ticker="TEST",
        cadence_sessions=2,
    )
    folds = walk_forward_folds(
        samples,
        minimum_train=10,
        validation_size=4,
        test_size=4,
        step_size=4,
        embargo_sessions=5,
    )
    by_date = {row["decision_date"]: row for row in samples}
    assert folds
    for fold in folds:
        train = [by_date[value] for value in fold["train_dates"]]
        validation = [by_date[value] for value in fold["validation_dates"]]
        test = [by_date[value] for value in fold["test_dates"]]
        assert max(row["exit_session_index"] for row in train) < (
            min(row["decision_session_index"] for row in validation) - 5
        )
        assert max(row["exit_session_index"] for row in validation) < (
            min(row["decision_session_index"] for row in test) - 5
        )


def test_metrics_and_high_confidence_hold_error() -> None:
    rows = [
        {
            "decision_date": "2025-01-01",
            "realized_label_7d": "SELL",
            "predicted_action": "HOLD",
            "confidence": 0.75,
            "asset_return_7d": -0.04,
            "benchmark_return_7d": 0.02,
        },
        {
            "decision_date": "2025-02-01",
            "realized_label_7d": "BUY",
            "predicted_action": "BUY",
            "confidence": 0.8,
            "asset_return_7d": 0.03,
            "benchmark_return_7d": 0.01,
        },
    ]
    report = score_predictions(rows)
    assert report["accuracy"] == 0.5
    assert report["balanced_accuracy"] == 0.5
    assert report["high_confidence_hold_errors"] == 1
    assert report["mean_net_strategy_return"] == 0.0145


def test_metrics_respect_fractional_exposure_and_precomputed_cost() -> None:
    report = score_predictions(
        [
            {
                "decision_date": "2025-01-01",
                "realized_label_7d": "BUY",
                "predicted_action": "BUY",
                "confidence": 0.8,
                "asset_return_7d": 0.04,
                "benchmark_return_7d": 0.01,
                "target_exposure_fraction": 0.25,
                "net_strategy_return_7d": 0.00975,
            }
        ]
    )
    assert report["cumulative_net_strategy_return"] == 0.00975
    assert report["mean_exposure_adjusted_alpha"] == 0.00725


def test_metrics_score_full_three_class_probabilities() -> None:
    report = score_predictions(
        [
            {
                "decision_date": "2025-01-01",
                "realized_label_7d": "SELL",
                "predicted_action": "BUY",
                "confidence": 0.85,
                "action_probabilities": {"buy": 0.85, "hold": 0.1, "sell": 0.05},
                "asset_return_7d": -0.04,
                "benchmark_return_7d": -0.01,
            }
        ]
    )
    assert report["multiclass_brier"] == 1.635
    assert report["multiclass_log_loss"] == 2.99573227


def test_all_baselines_are_scored() -> None:
    samples = build_labeled_samples(price_frame(), price_frame(), ticker="TEST")
    reports = baseline_reports(samples)
    assert set(reports) == {
        "always_hold",
        "momentum_20d",
        "sma50_rsi14",
        "always_buy_7d",
    }


def test_cached_predictions_are_joined_without_api_calls(tmp_path) -> None:
    samples = build_labeled_samples(price_frame(), price_frame(), ticker="TEST")
    sample = samples[0]
    run = tmp_path / "run"
    run.mkdir()
    (run / "evidence_compact.json").write_text(
        json.dumps(
            {
                "ticker": "TEST",
                "decision_time": sample["decision_date"] + "T16:00:00-05:00",
            }
        )
    )
    (run / "grounded_workflow.json").write_text(
        json.dumps(
            {
                "status": "succeeded",
                "protocol_version": 2,
                "decision": {"action": "HOLD", "confidence": 0.75},
            }
        )
    )
    predictions, missing = find_cached_predictions(samples, tmp_path)
    assert predictions[0]["decision_date"] == sample["decision_date"]
    assert predictions[0]["predicted_action"] == "HOLD"
    assert predictions[0]["protocol_version"] == 2
    assert sample["decision_date"] not in missing
