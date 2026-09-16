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
from quant_ai.grounded_workflow import run_file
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
    return {
        name: {"action": action, "correct": action == realized}
        for name, action in sample["baselines"].items()
    }


def run_controlled_batch(
    *,
    replay_manifest_path: Path,
    study_path: Path,
    storage: Path,
    api_key: str,
    decision_dates: list[date],
    model: str = "gemini-3.1-pro-preview",
    max_dates: int = 1,
    max_requests_per_date: int = 11,
    max_estimated_cost_per_date_usd: float = 5.0,
    input_usd_per_million: float = 2.0,
    output_usd_per_million: float = 12.0,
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
            "input_usd_per_million": input_usd_per_million,
            "output_usd_per_million_including_thinking": output_usd_per_million,
        },
        "dates": {},
    }
    write_json_atomic(output, manifest)
    for selected_date in decision_dates:
        key = selected_date.isoformat()
        replay_entry = replay.get("dates", {}).get(key)
        if not replay_entry or replay_entry.get("status") != "eligible":
            manifest["dates"][key] = {
                "status": "blocked",
                "error": "date is not eligible in the evidence replay manifest",
            }
            write_json_atomic(output, manifest)
            continue
        compact_path = Path(replay_entry["compact_path"])
        try:
            preflight = preflight_compact(compact_path, selected_date)
            workflow_path = compact_path.with_name("grounded_workflow.json")
            reused = False
            if workflow_path.exists():
                previous = json.loads(workflow_path.read_text())
                reused = (
                    previous.get("status") == "succeeded"
                    and previous.get("model") == model
                    and previous.get("compact_sha256") == preflight["compact_sha256"]
                )
            workflow_path = run_file(
                compact_path,
                model=model,
                api_key=api_key,
                input_usd_per_million=input_usd_per_million,
                output_usd_per_million=output_usd_per_million,
                max_requests=max_requests_per_date,
                max_estimated_cost_usd=max_estimated_cost_per_date_usd,
            )
            evaluation_path = evaluate_artifact(workflow_path, compact_path)
            workflow = json.loads(workflow_path.read_text())
            evaluation = json.loads(evaluation_path.read_text())
            manifest["dates"][key] = {
                "status": "succeeded",
                "reused_success": reused,
                "preflight": preflight,
                "workflow_path": str(workflow_path),
                "evaluation_path": str(evaluation_path),
                "usage": workflow.get("usage"),
                "decision": workflow["decision"],
                "evaluation": {
                    "execution_date": evaluation["execution_date"],
                    "realized_label_7d": evaluation["realized_label_7d"],
                    "action_correct": evaluation["action_correct"],
                    "asset_return_7d": evaluation["horizons"]["7"]["asset_return"],
                    "benchmark_return_7d": evaluation["horizons"]["7"][
                        "benchmark_return"
                    ],
                    "alpha_7d": evaluation["horizons"]["7"]["alpha"],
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
        write_json_atomic(output, manifest)
    statuses = [item["status"] for item in manifest["dates"].values()]
    manifest["status"] = "completed"
    manifest["summary"] = {
        "succeeded": statuses.count("succeeded"),
        "blocked": statuses.count("blocked"),
        "failed": statuses.count("failed"),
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
    parser.add_argument("--max-requests-per-date", type=int, default=11)
    parser.add_argument("--max-cost-per-date", type=float, default=5.0)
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
    )
    print(json.dumps(json.loads(output.read_text()), indent=2))


if __name__ == "__main__":
    main()
