"""Preflight coverage gates for paid grounded predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from quant_ai.evidence_extractor import CompactEvidenceBundle
from quant_ai.provenance import write_json_atomic

MINIMUM_COUNTS = {
    "market": 8,
    "fundamentals": 4,
    "macro": 4,
    "news_or_regulatory": 1,
}


def audit_evidence_coverage(bundle: CompactEvidenceBundle) -> dict[str, Any]:
    """Return a deterministic paid-run gate; warnings never silently become facts."""
    cutoff = bundle.decision_time.date()
    counts = Counter(fact.modality for fact in bundle.facts)
    blockers: list[str] = []
    blockers.extend(bundle.event_coverage_blockers)
    if bundle.extractor_version.startswith("compact-evidence-v3") and not (
        bundle.filing_discovery_complete
    ):
        blockers.append("SEC filing discovery was not completed; rebuild evidence")
    warnings = list(bundle.warnings)
    future = [fact.fact_id for fact in bundle.facts if fact.as_of > cutoff]
    if future:
        blockers.append("Facts dated after decision_time: " + ", ".join(future))
    requirements = {
        "market": counts["market"],
        "fundamentals": counts["fundamentals"],
        "macro": counts["macro"],
        "news_or_regulatory": counts["news"] + counts["regulatory"],
    }
    for modality, minimum in MINIMUM_COUNTS.items():
        if requirements[modality] < minimum:
            blockers.append(
                f"Insufficient {modality} coverage: {requirements[modality]} < {minimum}"
            )
    market_dates = [fact.as_of for fact in bundle.facts if fact.modality == "market"]
    if market_dates and (cutoff - max(market_dates)).days > 7:
        blockers.append("Latest market fact is more than 7 calendar days old")
    fundamental_dates = [fact.as_of for fact in bundle.facts if fact.modality == "fundamentals"]
    if fundamental_dates and (cutoff - max(fundamental_dates)).days > 550:
        blockers.append("Latest fundamental fact is more than 550 calendar days old")
    macro_dates = [fact.as_of for fact in bundle.facts if fact.modality == "macro"]
    if macro_dates and (cutoff - max(macro_dates)).days > 120:
        blockers.append("Latest macro fact is more than 120 calendar days old")
    required_topics = {
        "iphone": any("iphone_revenue" in fact.fact_id for fact in bundle.facts),
        "services": any("services_" in fact.fact_id for fact in bundle.facts),
        "market_trend": any(
            fact.fact_id in {"market.close_50_sma.latest", "market.close_200_sma.latest"}
            for fact in bundle.facts
        ),
    }
    if bundle.ticker in {"MSFT", "NVDA"}:
        required_topics = {
            metric: any(f.fact_id.startswith(f"fundamentals.{metric}.") for f in bundle.facts)
            for metric in ("total_revenue", "net_income", "eps_diluted", "gross_margin_pct")
        } | {"market_trend": required_topics["market_trend"]}
    elif bundle.ticker != "AAPL":
        blockers.append(f"Unsupported evidence profile: {bundle.ticker}")
    for topic, present in required_topics.items():
        if not present:
            blockers.append(f"Required topic is absent: {topic}")
    return {
        "coverage_schema_version": 1,
        "ticker": bundle.ticker,
        "decision_time": bundle.decision_time.isoformat(),
        "eligible_for_paid_prediction": not blockers,
        "counts": dict(counts),
        "requirements": requirements,
        "required_topics": required_topics,
        "blockers": blockers,
        "warnings": warnings,
        "policy": {
            "minimum_counts": MINIMUM_COUNTS,
            "maximum_staleness_calendar_days": {
                "market": 7,
                "fundamentals": 550,
                "macro": 120,
            },
        },
    }


def audit_file(source: Path, output: Path | None = None) -> Path:
    bundle = CompactEvidenceBundle.model_validate_json(source.read_bytes())
    report = audit_evidence_coverage(bundle)
    target = output or source.with_name("evidence_coverage.json")
    write_json_atomic(target, report)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit compact evidence before a paid run")
    parser.add_argument("compact", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = audit_file(args.compact, args.output)
    report = json.loads(target.read_text())
    print(json.dumps(report, indent=2))
    if not report["eligible_for_paid_prediction"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
