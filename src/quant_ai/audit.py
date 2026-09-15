from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from quant_ai.provenance import write_json_atomic

REPORT_FIELDS = (
    "market_report",
    "sentiment_report",
    "news_report",
    "fundamentals_report",
    "investment_plan",
    "final_trade_decision",
)
CURRENT_ONLY_ANALYSTS = {"social", "news", "fundamentals"}
YEAR_PATTERN = re.compile(r"\b(20\d{2})\b")
PLAIN_DOLLAR_PATTERN = re.compile(
    r"\$(\d+(?:\.\d+)?)\b(?!\s*(?:K|M|B|T|Trillion|Billion|Million)\b)", re.I
)
CLOSE_PATTERN = re.compile(r"closed at \*{0,2}\$(\d+(?:\.\d+)?)", re.I)


@dataclass(frozen=True)
class Finding:
    severity: str
    code: str
    message: str
    field: str | None = None


def audit_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    findings: list[Finding] = []
    request = manifest.get("request") or {}
    cutoff = date.fromisoformat(request["decision_date"])
    created = datetime.fromisoformat(manifest["created_at"]).date()
    analysts = set((manifest.get("experiment") or {}).get("analysts") or [])

    unsafe = sorted(analysts & CURRENT_ONLY_ANALYSTS)
    if cutoff < created and unsafe:
        findings.append(
            Finding(
                "critical",
                "CURRENT_ONLY_SOURCES_IN_HISTORICAL_RUN",
                "Historical run enabled analysts without verified point-in-time inputs: "
                + ", ".join(unsafe),
            )
        )

    state = manifest.get("state")
    state = state if isinstance(state, dict) else {}
    for field in REPORT_FIELDS:
        text = state.get(field)
        if not isinstance(text, str):
            continue
        future_years = sorted(
            {int(year) for year in YEAR_PATTERN.findall(text) if int(year) > cutoff.year}
        )
        if future_years:
            findings.append(
                Finding(
                    "warning",
                    "FUTURE_YEAR_IN_REPORT",
                    f"Report references years after the decision year: {future_years}",
                    field,
                )
            )

    market_text = state.get("market_report") or ""
    sentiment_text = state.get("sentiment_report") or ""
    close_match = CLOSE_PATTERN.search(market_text)
    if close_match and sentiment_text:
        close = float(close_match.group(1))
        prices = {float(raw) for raw in PLAIN_DOLLAR_PATTERN.findall(sentiment_text)}
        suspicious = sorted(
            value for value in prices if value > close * 1.25 or value < close * 0.75
        )
        if suspicious:
            findings.append(
                Finding(
                    "critical",
                    "CROSS_REPORT_PRICE_CONFLICT",
                    f"Sentiment prices {suspicious} conflict with the market close {close}",
                    "sentiment_report",
                )
            )

    findings.append(
        Finding(
            "warning",
            "RAW_EVIDENCE_NOT_CAPTURED",
            "Generated reports are present, but no timestamped raw evidence ledger was captured.",
        )
    )
    valid = not any(item.severity == "critical" for item in findings)
    return {
        "audit_schema_version": 1,
        "run_id": manifest.get("run_id"),
        "decision_date": cutoff.isoformat(),
        "valid_for_historical_evaluation": valid,
        "findings": [asdict(item) for item in findings],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a baseline manifest for temporal leakage")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = audit_manifest(manifest)
    if args.output:
        write_json_atomic(args.output, report)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["valid_for_historical_evaluation"] else 2)


if __name__ == "__main__":
    main()
