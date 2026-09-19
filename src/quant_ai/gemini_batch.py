"""Budgeted, resumable Gemini runs for eligible walk-forward dates."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from quant_ai.evaluation import evaluate_artifact
from quant_ai.evidence_extractor import CompactEvidenceBundle
from quant_ai.evidence_quality import audit_evidence_coverage
from quant_ai.grounded_workflow import WORKFLOW_PROTOCOL_VERSION, TradeDecision, run_file
from quant_ai.provenance import write_json_atomic


def preflight_compact(compact_path: Path, expected_date: date) -> dict[str, Any]:
    payload = compact_path.read_bytes()
    bundle = CompactEvidenceBundle.model_validate_json(payload)
    if bundle.decision_time.date() != expected_date:
        raise ValueError("compact decision date does not match selected batch date")
    coverage = audit_evidence_coverage(bundle)
    if not coverage["eligible_for_paid_prediction"]:
        raise ValueError("coverage gate failed: " + "; ".join(coverage["blockers"]))
    future = [fact.fact_id for fact in bundle.facts if fact.as_of > expected_date]
    if future:
        raise ValueError(f"post-cutoff compact facts: {future}")
    fundamentals = [
        {
            "fact_id": fact.fact_id,
            "as_of": fact.as_of.isoformat(),
            "source_evidence_ids": fact.source_evidence_ids,
        }
        for fact in bundle.facts
        if fact.modality == "fundamentals"
    ]
    fiscal_years = sorted(
        {
            int(part[2:])
            for fact in fundamentals
            for part in fact["fact_id"].split(".")
            if part.startswith("fy") and part[2:].isdigit()
        }
    )
    if not fiscal_years:
        raise ValueError("no fiscal year found in fundamental fact IDs")
    if max(fiscal_years) > expected_date.year:
        raise ValueError(f"future fiscal year in compact facts: {fiscal_years}")
    return {
        "compact_sha256": hashlib.sha256(payload).hexdigest(),
        "ticker": bundle.ticker,
        "decision_time": bundle.decision_time.isoformat(),
        "extractor_version": bundle.extractor_version,
        "fiscal_years": fiscal_years,
        "fundamental_sources": fundamentals,
        "coverage": coverage,
    }


def _baseline_comparison(study: dict[str, Any], decision_date: str, realized: str) -> dict:
    matches = [row for row in study["samples"] if row["decision_date"] == decision_date]
    if len(matches) != 1:
        raise ValueError(f"study has {len(matches)} samples for {decision_date}")
    sample = matches[0]
    baselines = dict(sample["baselines"])
    if "buy_and_hold" in baselines and "always_buy_7d" not in baselines:
        baselines["always_buy_7d"] = baselines.pop("buy_and_hold")
    return {
        name: {"action": action, "correct": action == realized}
        for name, action in baselines.items()
    }


def audit_decision_support(
    decision: TradeDecision, bundle: CompactEvidenceBundle
) -> dict[str, Any]:
    """Flag strong regulatory conclusions absent from their cited compact facts."""
    facts = {fact.fact_id: fact for fact in bundle.facts}
    findings: list[dict[str, str]] = []
    strong_terms = ("severe", "acute", "monetization", "fine", "financial impact")
    for index, claim in enumerate(decision.claims):
        cited = [facts[fact_id] for fact_id in claim.evidence_fact_ids]
        if cited and all(fact.modality == "regulatory" for fact in cited):
            support = " ".join(fact.statement.lower() for fact in cited)
            unsupported = [
                term for term in strong_terms if term in claim.text.lower() and term not in support
            ]
            if unsupported:
                findings.append(
                    {
                        "code": "UNSUPPORTED_REGULATORY_STRENGTH",
                        "field": f"claims[{index}]",
                        "message": "Unsupported terms: " + ", ".join(unsupported),
                    }
                )
    if decision.action_probabilities is not None:
        contributions = decision.modality_contributions or []
        expected_modalities = {fact.modality for fact in bundle.facts} | {"sentiment"}
        actual_modalities = {item.modality for item in contributions}
        missing_modalities = sorted(expected_modalities - actual_modalities)
        if missing_modalities:
            findings.append(
                {
                    "code": "MISSING_MODALITY_CONTRIBUTION",
                    "field": "modality_contributions",
                    "message": "Missing modalities: " + ", ".join(missing_modalities),
                }
            )
        for index, contribution in enumerate(contributions):
            if contribution.weight > 0 and not contribution.evidence_fact_ids:
                findings.append(
                    {
                        "code": "UNCITED_MODALITY_CONTRIBUTION",
                        "field": f"modality_contributions[{index}]",
                        "message": "Positive modality weight requires cited evidence.",
                    }
                )
    return {"valid_for_aggregation": not findings, "findings": findings}


def run_controlled_batch(
    *,
    replay_manifest_path: Path,
    study_path: Path,
    storage: Path,
    api_key: str,
    decision_dates: list[date],
    model: str = "gemini-3.1-pro-preview",
    max_dates: int = 1,
    max_requests_per_date: int = 12,
    max_estimated_cost_per_date_usd: float = 5.0,
    max_total_requests: int | None = None,
    max_total_estimated_cost_usd: float | None = None,
    input_usd_per_million: float = 2.0,
    output_usd_per_million: float = 12.0,
    protocol_version: int = WORKFLOW_PROTOCOL_VERSION,
) -> Path:
    if max_dates < 1:
        raise ValueError("max_dates must be positive")
    if len(decision_dates) > max_dates:
        raise ValueError(f"selected {len(decision_dates)} dates exceeds max_dates={max_dates}")
    replay = json.loads(replay_manifest_path.read_text())
    study = json.loads(study_path.read_text())
    replay_summary = replay.get("summary", {})
    replay_total = sum(
        int(replay_summary.get(name, 0)) for name in ("eligible", "blocked", "failed")
    )
    created_at = datetime.now(timezone.utc)
    output = (
        storage
        / "artifacts"
        / "gemini_batch"
        / f"{replay['ticker']}_{created_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_at": created_at.isoformat(),
        "model": model,
        "workflow_protocol_version": protocol_version,
        "replay_manifest_path": str(replay_manifest_path),
        "study_path": str(study_path),
        "evidence_replay_summary": replay_summary,
        "evidence_coverage_rate": (
            round(int(replay_summary.get("eligible", 0)) / replay_total, 8)
            if replay_total
            else None
        ),
        "blocked_evidence_dates": [
            key
            for key, value in replay.get("dates", {}).items()
            if value.get("status") == "blocked"
        ],
        "budgets": {
            "max_dates": max_dates,
            "max_requests_per_date": max_requests_per_date,
            "max_estimated_cost_per_date_usd": max_estimated_cost_per_date_usd,
            "max_total_requests": max_total_requests,
            "max_total_estimated_cost_usd": max_total_estimated_cost_usd,
            "input_usd_per_million": input_usd_per_million,
            "output_usd_per_million_including_thinking": output_usd_per_million,
        },
        "dates": {},
    }
    write_json_atomic(output, manifest)
    batch_requests = 0
    batch_cost = 0.0
    for selected_date in decision_dates:
        key = selected_date.isoformat()
        if (
            max_total_requests is not None
            and batch_requests + max_requests_per_date > max_total_requests
        ):
            manifest["dates"][key] = {
                "status": "budget_blocked",
                "error": "remaining total request budget cannot fund one bounded date",
            }
            write_json_atomic(output, manifest)
            continue
        if (
            max_total_estimated_cost_usd is not None
            and batch_cost + max_estimated_cost_per_date_usd
            > max_total_estimated_cost_usd
        ):
            manifest["dates"][key] = {
                "status": "budget_blocked",
                "error": "remaining total cost budget cannot fund one bounded date",
            }
            write_json_atomic(output, manifest)
            continue
        replay_entry = replay.get("dates", {}).get(key)
        if not replay_entry or replay_entry.get("status") != "eligible":
            manifest["dates"][key] = {
                "status": "blocked",
                "error": "date is not eligible in the evidence replay manifest",
            }
            write_json_atomic(output, manifest)
            continue
        compact_path = Path(replay_entry["compact_path"])
        workflow_path = compact_path.with_name(
            f"grounded_workflow.v{protocol_version}.json"
        )
        usage_before = {"requests_attempted": 0, "estimated_cost_usd": 0.0}
        try:
            preflight = preflight_compact(compact_path, selected_date)
            reused = False
            if workflow_path.exists():
                previous = json.loads(workflow_path.read_text())
                usage_before = (previous.get("usage") or {}).get("totals") or usage_before
                reused = (
                    previous.get("status") == "succeeded"
                    and previous.get("model") == model
                    and previous.get("compact_sha256") == preflight["compact_sha256"]
                    and previous.get("protocol_version") == protocol_version
                )
            workflow_path = run_file(
                compact_path,
                model=model,
                api_key=api_key,
                input_usd_per_million=input_usd_per_million,
                output_usd_per_million=output_usd_per_million,
                max_requests=max_requests_per_date,
                max_estimated_cost_usd=max_estimated_cost_per_date_usd,
                protocol_version=protocol_version,
            )
            evaluation_path = evaluate_artifact(workflow_path, compact_path)
            workflow = json.loads(workflow_path.read_text())
            evaluation = json.loads(evaluation_path.read_text())
            compact = CompactEvidenceBundle.model_validate_json(compact_path.read_bytes())
            decision = TradeDecision.model_validate(workflow["decision"])
            decision_audit = audit_decision_support(decision, compact)
            manifest["dates"][key] = {
                "status": "succeeded",
                "reused_success": reused,
                "preflight": preflight,
                "workflow_path": str(workflow_path),
                "evaluation_path": str(evaluation_path),
                "usage": workflow.get("usage"),
                "decision": workflow["decision"],
                "decision_audit": decision_audit,
                "valid_for_aggregation": decision_audit["valid_for_aggregation"],
                "evaluation": {
                    "execution_date": evaluation["execution_date"],
                    "realized_label_7d": evaluation["realized_label_7d"],
                    "action_correct": evaluation["action_correct"],
                    "asset_return_7d": evaluation["horizons"]["7"]["asset_return"],
                    "benchmark_return_7d": evaluation["horizons"]["7"][
                        "benchmark_return"
                    ],
                    "alpha_7d": evaluation["horizons"]["7"]["alpha"],
                    "target_exposure_fraction": evaluation["target_exposure_fraction"],
                    "net_strategy_return_7d": evaluation["net_strategy_return_7d"],
                    "probability_metrics": evaluation.get("probability_metrics"),
                },
                "baselines": _baseline_comparison(
                    study, key, evaluation["realized_label_7d"]
                ),
            }
        except Exception as exc:
            manifest["dates"][key] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        if workflow_path.exists():
            latest_workflow = json.loads(workflow_path.read_text())
            usage_after = (latest_workflow.get("usage") or {}).get("totals") or {}
            incremental_requests = max(
                0,
                int(usage_after.get("requests_attempted", 0))
                - int(usage_before.get("requests_attempted", 0)),
            )
            incremental_cost = max(
                0.0,
                float(usage_after.get("estimated_cost_usd", 0.0))
                - float(usage_before.get("estimated_cost_usd", 0.0)),
            )
            batch_requests += incremental_requests
            batch_cost += incremental_cost
            manifest["dates"][key]["incremental_usage_this_batch"] = {
                "requests_attempted": incremental_requests,
                "estimated_cost_usd": round(incremental_cost, 6),
            }
        write_json_atomic(output, manifest)
    statuses = [item["status"] for item in manifest["dates"].values()]
    manifest["status"] = "completed"
    manifest["summary"] = {
        "succeeded": statuses.count("succeeded"),
        "blocked": statuses.count("blocked"),
        "failed": statuses.count("failed"),
        "budget_blocked": statuses.count("budget_blocked"),
        "incremental_requests": batch_requests,
        "incremental_estimated_cost_usd": round(batch_cost, 6),
    }
    write_json_atomic(output, manifest)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a budgeted Gemini walk-forward batch")
    parser.add_argument("--replay-manifest", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--date", type=date.fromisoformat, action="append", required=True)
    parser.add_argument("--model", default="gemini-3.1-pro-preview")
    parser.add_argument("--max-dates", type=int, default=1)
    parser.add_argument("--max-requests-per-date", type=int, default=12)
    parser.add_argument("--max-cost-per-date", type=float, default=5.0)
    parser.add_argument("--max-total-requests", type=int)
    parser.add_argument("--max-total-cost", type=float)
    args = parser.parse_args()
    api_key = __import__("os").environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise SystemExit("GOOGLE_API_KEY is required")
    output = run_controlled_batch(
        replay_manifest_path=args.replay_manifest,
        study_path=args.study,
        storage=args.storage,
        api_key=api_key,
        decision_dates=args.date,
        model=args.model,
        max_dates=args.max_dates,
        max_requests_per_date=args.max_requests_per_date,
        max_estimated_cost_per_date_usd=args.max_cost_per_date,
        max_total_requests=args.max_total_requests,
        max_total_estimated_cost_usd=args.max_total_cost,
    )
    print(json.dumps(json.loads(output.read_text()), indent=2))


if __name__ == "__main__":
    main()
