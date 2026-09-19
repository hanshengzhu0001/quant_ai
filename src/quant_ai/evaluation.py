"""Leakage-aware realized-outcome evaluation for grounded decisions."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quant_ai.grounded_workflow import TradeDecision
from quant_ai.provenance import write_json_atomic


def _normalize_frame(frame):
    import pandas as pd

    df = frame.copy()
    if "Date" not in df.columns:
        df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_convert(None)
    return df.dropna(subset=["Date", "Open", "Close"]).sort_values("Date")


def evaluate_frames(
    decision: TradeDecision,
    *,
    decision_time: datetime,
    asset_frame,
    benchmark_frame,
    round_trip_cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Evaluate at the next tradable open without exposing outcomes to inference."""
    import pandas as pd

    asset = _normalize_frame(asset_frame)
    benchmark = _normalize_frame(benchmark_frame)
    cutoff = pd.Timestamp(decision_time.date())
    history = asset[asset["Date"] <= cutoff]
    future = asset[asset["Date"] > cutoff]
    benchmark_future = benchmark[benchmark["Date"] > cutoff]
    if len(history) < 21:
        raise ValueError("at least 21 pre-decision rows are required for volatility")
    if len(future) < 15 or len(benchmark_future) < 15:
        raise ValueError("at least 15 future trading rows are required")

    execution = future.iloc[0]
    execution_date = execution["Date"].date()
    execution_open = float(execution["Open"])
    horizons: dict[str, dict[str, Any]] = {}
    for horizon in (3, 7, 15):
        exit_row = future.iloc[horizon - 1]
        benchmark_entry = benchmark_future.iloc[0]
        benchmark_exit = benchmark_future.iloc[horizon - 1]
        asset_return = float(exit_row["Close"] / execution_open - 1)
        benchmark_return = float(benchmark_exit["Close"] / benchmark_entry["Open"] - 1)
        path = future.iloc[:horizon]
        horizons[str(horizon)] = {
            "exit_date": exit_row["Date"].date().isoformat(),
            "exit_close": round(float(exit_row["Close"]), 6),
            "asset_return": round(asset_return, 8),
            "benchmark_return": round(benchmark_return, 8),
            "alpha": round(asset_return - benchmark_return, 8),
            "max_adverse_move": round(float(path["Low"].min() / execution_open - 1), 8),
            "max_favorable_move": round(float(path["High"].max() / execution_open - 1), 8),
        }

    daily_vol = float(history["Close"].pct_change().tail(20).std(ddof=1))
    horizon_vol = daily_vol * math.sqrt(7)
    neutral_threshold = max(round_trip_cost_bps / 10_000, 0.5 * horizon_vol)
    realized_7d = horizons["7"]["asset_return"]
    realized_label = (
        "BUY"
        if realized_7d > neutral_threshold
        else "SELL"
        if realized_7d < -neutral_threshold
        else "HOLD"
    )
    predicted = decision.action.value
    correct = predicted == realized_label
    confidence_loss = (decision.confidence - (1.0 if correct else 0.0)) ** 2
    probability_metrics = None
    if decision.action_probabilities is not None:
        probabilities = {
            "BUY": decision.action_probabilities.buy,
            "HOLD": decision.action_probabilities.hold,
            "SELL": decision.action_probabilities.sell,
        }
        probability_metrics = {
            "probabilities": probabilities,
            "multiclass_brier": round(
                sum(
                    (probability - (1.0 if label == realized_label else 0.0)) ** 2
                    for label, probability in probabilities.items()
                ),
                8,
            ),
            "log_loss": round(-math.log(max(probabilities[realized_label], 1e-15)), 8),
        }
    signed_exposure = {
        "BUY": decision.position_size_fraction,
        "HOLD": 0.0,
        "SELL": -decision.position_size_fraction,
    }[predicted]
    net_strategy_return = (
        signed_exposure * realized_7d
        - (round_trip_cost_bps / 10_000) * abs(signed_exposure)
    )
    return {
        "evaluation_schema_version": 1,
        "decision_time": decision_time.isoformat(),
        "execution_rule": "next_trading_session_open",
        "execution_date": execution_date.isoformat(),
        "execution_open": round(execution_open, 6),
        "fixed_horizon_trading_days": 7,
        "round_trip_cost_bps": round_trip_cost_bps,
        "predecision_daily_volatility_20d": round(daily_vol, 8),
        "neutral_threshold_7d": round(neutral_threshold, 8),
        "predicted_action": predicted,
        "model_confidence": decision.confidence,
        "target_exposure_fraction": signed_exposure,
        "net_strategy_return_7d": round(net_strategy_return, 8),
        "realized_label_7d": realized_label,
        "action_correct": correct,
        "provisional_binary_confidence_loss": round(confidence_loss, 8),
        "probability_metrics": probability_metrics,
        "horizons": horizons,
        "notes": [
            "HOLD is evaluated as a neutral directional class, not as an existing-position PnL.",
            "Confidence calibration requires many out-of-sample decisions.",
            "Yahoo adjusted history is a prototype source and may reflect later "
            "corporate-action revisions.",
        ],
    }


def evaluate_artifact(
    workflow_path: Path,
    compact_path: Path,
    *,
    benchmark: str = "SPY",
    output: Path | None = None,
) -> Path:
    import yfinance as yf

    workflow = json.loads(workflow_path.read_text())
    if workflow.get("status") != "succeeded" or not workflow.get("decision"):
        raise ValueError("workflow artifact does not contain a successful decision")
    compact = json.loads(compact_path.read_text())
    decision_payload = dict(workflow["decision"])
    original_horizon = decision_payload.get("horizon_trading_days")
    original_position = decision_payload.get("position_size_fraction")
    # The first successful grounded artifact allowed the portfolio manager to
    # choose 1-60 days. Evaluation policy is fixed ex ante at seven days, so
    # migrate that artifact without pretending its original horizon was seven.
    decision_payload["horizon_trading_days"] = 7
    if int(workflow.get("protocol_version", 1)) < 2:
        decision_payload["position_size_fraction"] = (
            0.0 if decision_payload.get("action") == "HOLD" else 1.0
        )
    decision = TradeDecision.model_validate(decision_payload)
    decision_time = datetime.fromisoformat(compact["decision_time"])
    ticker = compact["ticker"]
    start = decision_time.date() - timedelta(days=90)
    end = decision_time.date() + timedelta(days=45)
    kwargs = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "auto_adjust": True,
        "progress": False,
        "multi_level_index": False,
    }
    asset = yf.download(ticker, **kwargs)
    benchmark_frame = yf.download(benchmark, **kwargs)
    report = evaluate_frames(
        decision,
        decision_time=decision_time,
        asset_frame=asset,
        benchmark_frame=benchmark_frame,
    )
    report.update(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "ticker": ticker,
            "benchmark": benchmark,
            "workflow_path": str(workflow_path),
            "compact_path": str(compact_path),
            "original_model_horizon_trading_days": original_horizon,
            "original_model_position_size_fraction": original_position,
            "workflow_protocol_version": workflow.get("protocol_version", 1),
        }
    )
    protocol_version = int(workflow.get("protocol_version", 1))
    default_name = (
        f"evaluation.v{protocol_version}.json"
        if protocol_version >= 2
        else "evaluation.json"
    )
    target = output or workflow_path.with_name(default_name)
    write_json_atomic(target, report)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a grounded historical decision")
    parser.add_argument("workflow", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = evaluate_artifact(
        args.workflow, args.compact, benchmark=args.benchmark, output=args.output
    )
    print(json.dumps(json.loads(output.read_text()), indent=2))


if __name__ == "__main__":
    main()
