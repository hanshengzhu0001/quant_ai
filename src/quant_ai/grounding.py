"""Build and validate a citation-based evidence boundary for baseline artifacts."""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_ai.provenance import write_json_atomic


class Action(str, Enum):
    STRONG_SELL = "Strong Sell"
    SELL = "Sell"
    HOLD = "Hold"
    BUY = "Buy"
    STRONG_BUY = "Strong Buy"


class LedgerEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    ticker: str
    modality: Literal["market", "fundamentals", "news", "sentiment", "macro"]
    metric: str
    value: float
    unit: str
    as_of: date
    source_kind: Literal["raw", "derived_from_report"]
    source_field: str


class GroundedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    evidence_ids: list[str] = Field(min_length=1)


class GroundedDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Action
    horizon_trading_days: int = Field(ge=1, le=252)
    confidence: float = Field(ge=0, le=1)
    claims: list[GroundedClaim] = Field(min_length=1)
    invalidation: GroundedClaim

    @model_validator(mode="after")
    def unique_claim_citations(self):
        for claim in [*self.claims, self.invalidation]:
            if len(claim.evidence_ids) != len(set(claim.evidence_ids)):
                raise ValueError("a claim contains duplicate evidence IDs")
        return self


TABLE_METRICS: tuple[tuple[str, str, str], ...] = (
    ("close", r"Close Price", "USD"),
    ("ema_10", r"10 EMA", "USD"),
    ("sma_50", r"50 SMA", "USD"),
    ("rsi_14", r"RSI", "index"),
    ("bollinger_lower", r"Bollinger Lower", "USD"),
    ("vwma", r"VWMA", "USD"),
)
MACD_ROW = re.compile(
    r"\|\s*\*{0,2}MACD\s*/\s*Hist\*{0,2}\s*\|\s*"
    r"\$?(-?\d+(?:\.\d+)?)\s*/\s*\$?(-?\d+(?:\.\d+)?)\s*\|",
    re.I,
)
SMA_200 = re.compile(r"200\s+(?:day\s+)?SMA\s*\(?\$?(-?\d+(?:\.\d+)?)\)?", re.I)


def _table_value(report: str, label: str) -> float | None:
    match = re.search(
        rf"\|\s*\*{{0,2}}{label}\*{{0,2}}\s*\|\s*\$?(-?\d+(?:\.\d+)?)\b",
        report,
        re.I,
    )
    return float(match.group(1)) if match else None


def extract_market_ledger(manifest: dict[str, Any]) -> list[LedgerEvidence]:
    """Extract conservative numeric facts from the market report's summary table.

    These entries are explicitly marked ``derived_from_report``. They help enforce
    citations now, but do not replace raw vendor responses in a leakage-safe run.
    """
    state = manifest.get("state") if isinstance(manifest.get("state"), dict) else {}
    report = state.get("market_report") or ""
    request = manifest.get("request") or {}
    ticker = str(request["ticker"])
    as_of = date.fromisoformat(str(request["decision_date"]))
    values: list[tuple[str, float, str]] = []
    for metric, label, unit in TABLE_METRICS:
        value = _table_value(report, label)
        if value is not None:
            values.append((metric, value, unit))
    macd = MACD_ROW.search(report)
    if macd:
        values.extend(
            (
                ("macd", float(macd.group(1)), "index"),
                ("macd_histogram", float(macd.group(2)), "index"),
            )
        )
    sma_200 = SMA_200.search(report)
    if sma_200:
        values.append(("sma_200", float(sma_200.group(1)), "USD"))

    # Keep IDs stable across reruns of the same ticker/date and reject duplicates.
    unique = {metric: (value, unit) for metric, value, unit in values}
    return [
        LedgerEvidence(
            evidence_id=f"market.{ticker}.{as_of.isoformat()}.{metric}",
            ticker=ticker,
            modality="market",
            metric=metric,
            value=value,
            unit=unit,
            as_of=as_of,
            source_kind="derived_from_report",
            source_field="state.market_report",
        )
        for metric, (value, unit) in sorted(unique.items())
    ]


def validate_decision(
    decision: GroundedDecision, ledger: list[LedgerEvidence]
) -> list[dict[str, str]]:
    known = {item.evidence_id for item in ledger}
    findings: list[dict[str, str]] = []
    for index, claim in enumerate([*decision.claims, decision.invalidation]):
        missing = sorted(set(claim.evidence_ids) - known)
        if missing:
            findings.append(
                {
                    "code": "UNKNOWN_EVIDENCE_ID",
                    "field": f"claim[{index}]",
                    "message": f"Unknown evidence IDs: {', '.join(missing)}",
                }
            )
    return findings


def ground_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    ledger = extract_market_ledger(manifest)
    state = manifest.get("state") if isinstance(manifest.get("state"), dict) else {}
    final_text = state.get("final_trade_decision") or ""
    findings: list[dict[str, str]] = []
    if final_text:
        findings.append(
            {
                "code": "LEGACY_DECISION_HAS_NO_CITATIONS",
                "field": "state.final_trade_decision",
                "message": "The upstream free-text decision cannot be matched to evidence IDs.",
            }
        )
    if not ledger:
        findings.append(
            {
                "code": "NO_EXTRACTABLE_MARKET_EVIDENCE",
                "field": "state.market_report",
                "message": "No supported numeric facts were found in the market report table.",
            }
        )
    return {
        "grounding_schema_version": 1,
        "run_id": manifest.get("run_id"),
        "evidence_quality": "derived_only" if ledger else "none",
        "eligible_for_historical_evaluation": False,
        "eligibility_reason": (
            "Raw point-in-time vendor evidence and a cited decision are required."
        ),
        "ledger": [item.model_dump(mode="json") for item in ledger],
        "grounded_decision": None,
        "findings": findings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a grounded evidence ledger")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    result = ground_manifest(manifest)
    output = args.output or args.manifest.with_name("grounding.json")
    write_json_atomic(output, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["eligible_for_historical_evaluation"] else 2)


if __name__ == "__main__":
    main()
