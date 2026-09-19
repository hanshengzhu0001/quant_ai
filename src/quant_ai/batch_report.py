"""Aggregate frozen-protocol predictions without mixing legacy artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quant_ai.evidence_extractor import CompactEvidenceBundle
from quant_ai.gemini_batch import audit_decision_support
from quant_ai.grounded_workflow import TradeDecision, market_trend_anchor
from quant_ai.provenance import write_json_atomic
from quant_ai.walkforward import score_predictions


def _non_overlapping(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    previous_exit = -1
    for row in sorted(rows, key=lambda item: item["execution_session_index"]):
        if row["execution_session_index"] > previous_exit:
            selected.append(row)
            previous_exit = row["exit_session_index"]
    return selected


def _anchor_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    anchor_rows = [
        {
            **row,
            "predicted_action": row["anchor_action"],
            "confidence": 1.0,
            "action_probabilities": None,
        }
        for row in rows
    ]
    anchor_scored = score_predictions(anchor_rows) if anchor_rows else None
    classification_keys = (
        "count",
        "class_support",
        "confusion_matrix",
        "accuracy",
        "balanced_accuracy",
    )
    anchor_classification = (
        {key: anchor_scored[key] for key in classification_keys} if anchor_scored else None
    )
    disagreements = [
        {
            "decision_date": row["decision_date"],
            "llm_action": row["predicted_action"],
            "anchor_action": row["anchor_action"],
            "realized_label_7d": row["realized_label_7d"],
            "llm_correct": row["predicted_action"] == row["realized_label_7d"],
            "anchor_correct": row["anchor_action"] == row["realized_label_7d"],
        }
        for row in rows
        if row["predicted_action"] != row["anchor_action"]
    ]
    return {
        "action_agreement_rate": (
            round(
                sum(row["predicted_action"] == row["anchor_action"] for row in rows)
                / len(rows),
                8,
            )
            if rows
            else None
        ),
        "anchor_classification": anchor_classification,
        "disagreements": disagreements,
        "llm_correct_anchor_wrong": sum(
            item["llm_correct"] and not item["anchor_correct"] for item in disagreements
        ),
        "anchor_correct_llm_wrong": sum(
            item["anchor_correct"] and not item["llm_correct"] for item in disagreements
        ),
    }


def build_protocol_report(
    *,
    study_path: Path,
    replay_manifest_path: Path,
    artifact_root: Path,
    output: Path,
    protocol_version: int = 2,
    excluded_eligible_dates: set[str] | None = None,
) -> Path:
    study = json.loads(study_path.read_text())
    replay = json.loads(replay_manifest_path.read_text())
    samples = {row["decision_date"]: row for row in study["samples"]}
    eligible_compacts = {
        key: Path(value["compact_path"]).resolve()
        for key, value in replay["dates"].items()
        if value["status"] == "eligible"
    }
    eligible_dates = set(eligible_compacts)
    protocol_exclusions = excluded_eligible_dates or set()
    rows: dict[str, dict[str, Any]] = {}
    excluded: list[dict[str, str]] = []
    total_cost = 0.0
    total_requests = 0
    pattern = f"**/grounded_workflow.v{protocol_version}.json"
    for workflow_path in artifact_root.glob(pattern):
        compact_path = workflow_path.with_name("evidence_compact.json")
        evaluation_path = workflow_path.with_name(f"evaluation.v{protocol_version}.json")
        if not compact_path.exists() or not evaluation_path.exists():
            continue
        workflow = json.loads(workflow_path.read_text())
        compact = CompactEvidenceBundle.model_validate_json(compact_path.read_bytes())
        decision_date = compact.decision_time.date().isoformat()
        if decision_date not in eligible_dates or decision_date not in samples:
            continue
        if compact_path.resolve() != eligible_compacts[decision_date]:
            continue
        if workflow.get("status") != "succeeded":
            excluded.append({"decision_date": decision_date, "reason": "workflow_not_succeeded"})
            continue
        decision = TradeDecision.model_validate(workflow["decision"])
        anchor = market_trend_anchor(compact)
        audit = audit_decision_support(decision, compact)
        if not audit["valid_for_aggregation"]:
            excluded.append({"decision_date": decision_date, "reason": "decision_audit_failed"})
            continue
        evaluation = json.loads(evaluation_path.read_text())
        sample = samples[decision_date]
        totals = (workflow.get("usage") or {}).get("totals") or {}
        total_cost += float(totals.get("estimated_cost_usd", 0.0))
        total_requests += int(totals.get("requests_attempted", 0))
        rows[decision_date] = {
            "decision_date": decision_date,
            "execution_session_index": sample["execution_session_index"],
            "exit_session_index": sample["exit_session_index"],
            "predicted_action": decision.action.value,
            "anchor_action": anchor.action.value,
            "anchor_score": anchor.score,
            "confidence": decision.confidence,
            "action_probabilities": (
                decision.action_probabilities.model_dump(mode="json")
                if decision.action_probabilities
                else None
            ),
            "realized_label_7d": evaluation["realized_label_7d"],
            "asset_return_7d": evaluation["horizons"]["7"]["asset_return"],
            "benchmark_return_7d": evaluation["horizons"]["7"]["benchmark_return"],
            "target_exposure_fraction": evaluation["target_exposure_fraction"],
            "net_strategy_return_7d": evaluation["net_strategy_return_7d"],
            "workflow_path": str(workflow_path),
        }
    ordered = sorted(rows.values(), key=lambda row: row["decision_date"])
    classification = score_predictions(ordered) if ordered else None
    non_overlapping = _non_overlapping(ordered)
    trading = score_predictions(non_overlapping) if non_overlapping else None
    if classification:
        for key in (
            "mean_net_strategy_return",
            "cumulative_net_strategy_return",
            "maximum_drawdown",
            "mean_exposure_adjusted_alpha",
        ):
            classification.pop(key, None)
    replay_total = len(replay["dates"])
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol_version": protocol_version,
        "ticker": study["ticker"],
        "evidence_coverage": {
            "eligible": len(eligible_dates),
            "total": replay_total,
            "rate": round(len(eligible_dates) / replay_total, 8) if replay_total else None,
            "blocked_dates": sorted(set(replay["dates"]) - eligible_dates),
        },
        "formal_prediction_count": len(ordered),
        "pending_eligible_dates": sorted(eligible_dates - set(rows) - protocol_exclusions),
        "protocol_excluded_eligible_dates": sorted(protocol_exclusions),
        "excluded": excluded,
        "usage": {
            "requests_attempted": total_requests,
            "estimated_cost_usd": round(total_cost, 6),
        },
        "classification_all_formal_dates": classification,
        "deterministic_anchor_comparison": _anchor_comparison(ordered),
        "trading_non_overlapping_dates": {
            "dates": [row["decision_date"] for row in non_overlapping],
            "metrics": trading,
        },
        "predictions": ordered,
        "notes": [
            "Legacy protocol-v1 predictions are excluded from formal metrics.",
            "Classification uses all formal dates; trading metrics use non-overlapping windows.",
        ],
    }
    write_json_atomic(output, report)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate frozen-protocol Gemini predictions")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--replay-manifest", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-version", type=int, default=2)
    parser.add_argument("--exclude-date", action="append", default=[])
    args = parser.parse_args()
    target = build_protocol_report(
        study_path=args.study,
        replay_manifest_path=args.replay_manifest,
        artifact_root=args.artifact_root,
        output=args.output,
        protocol_version=args.protocol_version,
        excluded_eligible_dates=set(args.exclude_date),
    )
    print(json.dumps(json.loads(target.read_text()), indent=2))


if __name__ == "__main__":
    main()
