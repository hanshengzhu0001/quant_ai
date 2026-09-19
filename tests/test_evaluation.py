from datetime import datetime

import pandas as pd

from quant_ai.evaluation import evaluate_frames
from quant_ai.grounded_workflow import ActionProbabilities, CitedClaim, TradeDecision


def decision(action="HOLD", confidence=0.75):
    claim = CitedClaim(
        text="Known",
        direction="neutral",
        evidence_fact_ids=["market.close"],
    )
    return TradeDecision(
        action=action,
        confidence=confidence,
        horizon_trading_days=7,
        position_size_fraction=0.0 if action == "HOLD" else 0.5,
        thesis="Test",
        claims=[claim],
        invalidation=claim,
    )


def price_frame(future_growth=0.0):
    dates = pd.bdate_range("2024-11-15", periods=55)
    history = [100 + index * 0.1 for index in range(40)]
    future = [104 * (1 + future_growth * (index + 1) / 7) for index in range(15)]
    closes = history + future
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": closes,
            "High": [value * 1.01 for value in closes],
            "Low": [value * 0.99 for value in closes],
            "Close": closes,
        }
    )


def test_next_open_and_fixed_horizon_hold_evaluation() -> None:
    frame = price_frame(future_growth=0.0)
    cutoff = frame.iloc[39]["Date"].date().isoformat()
    result = evaluate_frames(
        decision(),
        decision_time=datetime.fromisoformat(f"{cutoff}T16:00:00-05:00"),
        asset_frame=frame,
        benchmark_frame=frame,
    )
    assert result["execution_date"] == frame.iloc[40]["Date"].date().isoformat()
    assert result["horizons"]["7"]["exit_date"] == frame.iloc[46]["Date"].date().isoformat()
    assert result["realized_label_7d"] == "HOLD"
    assert result["action_correct"] is True


def test_directional_move_is_not_labeled_hold() -> None:
    frame = price_frame(future_growth=-0.08)
    cutoff = frame.iloc[39]["Date"].date().isoformat()
    result = evaluate_frames(
        decision(),
        decision_time=datetime.fromisoformat(f"{cutoff}T16:00:00-05:00"),
        asset_frame=frame,
        benchmark_frame=price_frame(0.0),
    )
    assert result["realized_label_7d"] == "SELL"
    assert result["action_correct"] is False
    assert result["provisional_binary_confidence_loss"] == 0.5625


def test_v3_probability_metrics_use_realized_class_probability() -> None:
    frame = price_frame(future_growth=-0.08)
    cutoff = frame.iloc[39]["Date"].date().isoformat()
    predicted = decision(action="BUY", confidence=0.6).model_copy(
        update={
            "action_probabilities": ActionProbabilities(buy=0.6, hold=0.3, sell=0.1)
        }
    )
    result = evaluate_frames(
        predicted,
        decision_time=datetime.fromisoformat(f"{cutoff}T16:00:00-05:00"),
        asset_frame=frame,
        benchmark_frame=price_frame(0.0),
    )
    assert result["realized_label_7d"] == "SELL"
    assert result["probability_metrics"]["multiclass_brier"] == 1.26
    assert result["probability_metrics"]["log_loss"] == 2.30258509
