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
OFF_MODALITY_PATTERN = re.compile(
    r"\b(?:earnings|revenue|profit|margin|services|iphone|hardware|regulat\w*|"
    r"antitrust|doj|eu dma|app store|federal reserve|fed rate|interest rate|"
    r"macroeconomic|fundamental\w*)\b",
    re.I,
)
OUTSIDE_ACTION_PATTERN = re.compile(
    r"\b(?:covered calls?|cash-secured puts?|options? contracts?|write calls?)\b", re.I
)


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

    if manifest.get("status") != "succeeded":
        findings.append(
            Finding(
                "critical",
                "RUN_NOT_SUCCEEDED",
                f"Baseline run status is {manifest.get('status')!r}.",
            )
        )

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

    if analysts == {"market"}:
        downstream = "\n".join(
            str(state.get(field) or "")
            for field in ("investment_plan", "trader_investment_plan", "final_trade_decision")
        )
        off_modality = sorted({match.lower() for match in OFF_MODALITY_PATTERN.findall(downstream)})
        if off_modality:
            findings.append(
                Finding(
                    "critical",
                    "UNGROUNDED_MODALITY_CLAIMS",
                    "Market-only run introduced claims from absent modalities: "
                    + ", ".join(off_modality),
                    "downstream_decisions",
                )
            )
        outside_actions = sorted(
            {match.lower() for match in OUTSIDE_ACTION_PATTERN.findall(downstream)}
        )
        if outside_actions:
            findings.append(
                Finding(
                    "critical",
                    "ACTION_OUTSIDE_DECLARED_SPACE",
                    "Decision proposed instruments outside the five-class action space: "
                    + ", ".join(outside_actions),
                    "downstream_decisions",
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
