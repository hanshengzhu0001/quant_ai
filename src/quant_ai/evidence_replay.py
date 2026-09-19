"""Checkpointed evidence-only replay for walk-forward test dates."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_ai.evidence_builder import BuildConfig, build_evidence, load_build_config
from quant_ai.evidence_extractor import EXTRACTOR_VERSION, extract_file
from quant_ai.evidence_quality import audit_file
from quant_ai.market_evidence import augment_market_file
from quant_ai.provenance import write_json_atomic


def select_test_dates(study: dict, *, fold: int = 1, limit: int = 6) -> list[date]:
    matches = [item for item in study.get("folds", []) if item.get("fold") == fold]
    if not matches:
        raise ValueError(f"walk-forward fold {fold} does not exist")
    return [date.fromisoformat(value) for value in matches[0]["test_dates"][:limit]]


def config_for_date(template: BuildConfig, decision_date: date) -> BuildConfig:
    decision_time = datetime.combine(
        decision_date,
        time(16),
        tzinfo=ZoneInfo("America/New_York"),
    )
    return template.model_copy(update={"decision_time": decision_time})


def _latest_compact(storage: Path, ticker: str, decision_date: date) -> Path | None:
    candidates = sorted(
        (storage / "artifacts" / "evidence").glob(
            f"{decision_date.isoformat()}_{ticker}_*/evidence_compact.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        try:
            payload = json.loads(candidate.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("extractor_version") == EXTRACTOR_VERSION:
            return candidate
    return None


def replay_evidence(
    *,
    study_path: Path,
    config_path: Path,
    storage: Path,
    sec_user_agent: str,
    fred_api_key: str | None,
    fold: int = 1,
    limit: int = 6,
    force: bool = False,
) -> Path:
    """Build and audit evidence for a bounded test-fold batch; never call an LLM."""
    study = json.loads(study_path.read_text())
    template = load_build_config(config_path)
    if study["ticker"] != template.ticker:
        raise ValueError("study ticker does not match evidence config ticker")
    dates = select_test_dates(study, fold=fold, limit=limit)
    created_at = datetime.now(timezone.utc)
    output = (
        storage
        / "artifacts"
        / "evidence_replay"
        / f"{template.ticker}_fold{fold}_{created_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    manifest = {
        "schema_version": 1,
        "status": "running",
        "created_at": created_at.isoformat(),
        "ticker": template.ticker,
        "fold": fold,
        "limit": limit,
        "makes_llm_calls": False,
        "study_path": str(study_path),
        "config_path": str(config_path),
        "dates": {},
    }
    write_json_atomic(output, manifest)
    for decision_date in dates:
        key = decision_date.isoformat()
        try:
            compact_path = None if force else _latest_compact(
                storage, template.ticker, decision_date
            )
            reused = compact_path is not None
            if compact_path is None:
                run_dir = build_evidence(
                    config_for_date(template, decision_date),
                    storage=storage,
                    sec_user_agent=sec_user_agent,
                    fred_api_key=fred_api_key,
                )
                evidence_path = augment_market_file(
                    run_dir / "evidence.json", storage=storage
                )
                compact_path = extract_file(evidence_path)
            coverage_path = audit_file(compact_path)
            coverage = json.loads(coverage_path.read_text())
            manifest["dates"][key] = {
                "status": "eligible" if coverage["eligible_for_paid_prediction"] else "blocked",
                "reused": reused,
                "compact_path": str(compact_path),
                "coverage_path": str(coverage_path),
                "counts": coverage["counts"],
                "blockers": coverage["blockers"],
                "warnings": coverage["warnings"],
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
        "eligible": statuses.count("eligible"),
        "blocked": statuses.count("blocked"),
        "failed": statuses.count("failed"),
    }
    write_json_atomic(output, manifest)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build evidence for one walk-forward test fold")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--sec-user-agent", required=True)
    parser.add_argument("--fred-api-key")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = replay_evidence(
        study_path=args.study,
        config_path=args.config,
        storage=args.storage,
        sec_user_agent=args.sec_user_agent,
        fred_api_key=args.fred_api_key,
        fold=args.fold,
        limit=args.limit,
        force=args.force,
    )
    print(json.dumps(json.loads(output.read_text()), indent=2))


if __name__ == "__main__":
    main()
