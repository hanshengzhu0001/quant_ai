"""Deterministically compress raw evidence into citation-ready facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_ai.evidence_builder import EvidenceBundle, EvidenceRecord
from quant_ai.provenance import write_json_atomic

EXTRACTOR_VERSION = "compact-evidence-v3.5"
NUMBER = r"([\d,]+(?:\.\d+)?)"
MACRO_UNITS = {
    "CPIAUCSL": "index",
    "UNRATE": "percent",
    "FEDFUNDS": "percent",
    "DGS10": "percent",
}
MACRO_NAMES = {
    "CPIAUCSL": "Consumer Price Index",
    "UNRATE": "Unemployment rate",
    "FEDFUNDS": "Federal funds rate",
    "DGS10": "10-year Treasury yield",
}


class CompactFact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fact_id: str
    modality: Literal["market", "fundamentals", "macro", "regulatory", "news"]
    statement: str
    as_of: date
    source_evidence_ids: list[str] = Field(min_length=1)
    value: float | None = None
    unit: str | None = None
    calculation: str | None = None


class CompactEvidenceBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    extractor_version: str = EXTRACTOR_VERSION
    ticker: str
    decision_time: datetime
    generated_at: datetime
    source_bundle_sha256: str
    facts: list[CompactFact]
    warnings: list[str] = Field(default_factory=list)
    event_coverage_blockers: list[str] = Field(default_factory=list)
    filing_discovery_complete: bool = False

    @model_validator(mode="after")
    def unique_fact_ids(self):
        ids = [fact.fact_id for fact in self.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate compact fact IDs")
        return self


def _number(raw: str) -> float:
    return float(raw.replace(",", ""))


def _growth(current: float, prior: float) -> float:
    return (current / prior - 1) * 100


def _match_pair(text: str, pattern: str) -> tuple[float, float] | None:
    match = re.search(pattern, text, re.I)
    if not match:
        return None
    return _number(match.group(1)), _number(match.group(2))


def apple_fiscal_year(record: EvidenceRecord) -> int:
    """Infer Apple's filing fiscal year without hard-coding a research date.

    Apple files its annual report shortly after fiscal year end, so acceptance
    year is the safe fallback. Explicit filing text wins when available.
    """
    patterns = (
        r"fiscal\s+(?:year|2024 year)\s+(20\d{2})",
        r"(20\d{2})\s+form\s+10-k",
        r"for the fiscal year ended.*?\b(20\d{2})\b",
    )
    for pattern in patterns:
        match = re.search(pattern, record.fact[:20_000], re.I)
        if match:
            return int(match.group(1))
    return record.available_at.year


def extract_apple_annual_facts(record: EvidenceRecord) -> list[CompactFact]:
    """Extract selected values from an Apple annual-report table."""
    text = record.fact
    fiscal_year = apple_fiscal_year(record)
    prior_year = fiscal_year - 1
    period = f"fy{fiscal_year}"
    as_of = record.available_at.date()
    source = [record.evidence_id]
    facts: list[CompactFact] = []
    category_patterns = {
        "iphone_revenue": rf"iPhone\s+\$\s*{NUMBER}.*?\$\s*{NUMBER}",
        "mac_revenue": rf"Mac\s+{NUMBER}\s+\d+\s*%\s+{NUMBER}",
        "ipad_revenue": rf"iPad\s+{NUMBER}\s+\(?\d+\)?\s*%\s+{NUMBER}",
        "wearables_revenue": (
            rf"Wearables, Home and Accessories\s+{NUMBER}\s+\(?\d+\)?\s*%\s+{NUMBER}"
        ),
        "services_revenue": rf"Services\s+\(1\)\s+{NUMBER}\s+\d+\s*%\s+{NUMBER}",
    }
    labels = {
        "iphone_revenue": "iPhone net sales",
        "mac_revenue": "Mac net sales",
        "ipad_revenue": "iPad net sales",
        "wearables_revenue": "Wearables, Home and Accessories net sales",
        "services_revenue": "Services net sales",
    }
    for key, pattern in category_patterns.items():
        pair = _match_pair(text, pattern)
        if not pair:
            continue
        current, prior = pair
        growth = _growth(current, prior)
        facts.append(
            CompactFact(
                fact_id=f"fundamentals.{key}.{period}",
                modality="fundamentals",
                statement=(
                    f"FY{fiscal_year} {labels[key]} were ${current:,.0f} million versus "
                    f"${prior:,.0f} million in FY{prior_year} "
                    f"({growth:+.1f}% year over year)."
                ),
                as_of=as_of,
                source_evidence_ids=source,
                value=current,
                unit="USD million",
                calculation=f"({current} / {prior} - 1) * 100 = {growth:.2f}%",
            )
        )

    margin = re.search(
        rf"Gross margin:\s+Products\s+\$\s*{NUMBER}.*?Services\s+{NUMBER}\s+{NUMBER}"
        rf".*?Gross margin percentage:.*?Services\s+{NUMBER}\s*%\s+{NUMBER}\s*%",
        text,
        re.I,
    )
    if margin:
        service_margin, prior_margin_dollars = _number(margin.group(2)), _number(margin.group(3))
        service_margin_pct, prior_margin_pct = _number(margin.group(4)), _number(margin.group(5))
        facts.extend(
            [
                CompactFact(
                    fact_id=f"fundamentals.services_gross_margin.{period}",
                    modality="fundamentals",
                    statement=(
                        f"FY{fiscal_year} Services gross margin was "
                        f"${service_margin:,.0f} million versus "
                        f"${prior_margin_dollars:,.0f} million in FY{prior_year}."
                    ),
                    as_of=as_of,
                    source_evidence_ids=source,
                    value=service_margin,
                    unit="USD million",
                ),
                CompactFact(
                    fact_id=f"fundamentals.services_gross_margin_pct.{period}",
                    modality="fundamentals",
                    statement=(
                        f"FY{fiscal_year} Services gross margin percentage was "
                        f"{service_margin_pct:.1f}% versus {prior_margin_pct:.1f}% "
                        f"in FY{prior_year}."
                    ),
                    as_of=as_of,
                    source_evidence_ids=source,
                    value=service_margin_pct,
                    unit="percent",
                ),
            ]
        )

    china = _match_pair(
        text,
        rf"Greater China\s+{NUMBER}\s+\(?\d+\)?\s*%\s+{NUMBER}",
    )
    if china:
        current, prior = china
        growth = _growth(current, prior)
        facts.append(
            CompactFact(
                fact_id=f"fundamentals.greater_china_revenue.{period}",
                modality="fundamentals",
                statement=(
                    f"FY{fiscal_year} Greater China net sales were ${current:,.0f} million "
                    f"versus ${prior:,.0f} million in FY{prior_year} "
                    f"({growth:+.1f}% year over year)."
                ),
                as_of=as_of,
                source_evidence_ids=source,
                value=current,
                unit="USD million",
                calculation=f"({current} / {prior} - 1) * 100 = {growth:.2f}%",
            )
        )
    return facts


def extract_macro_facts(records: list[EvidenceRecord]) -> list[CompactFact]:
    by_series: dict[str, list[EvidenceRecord]] = {}
    for record in records:
        if record.modality == "macro" and record.value is not None:
            by_series.setdefault(record.entity_id, []).append(record)

    facts: list[CompactFact] = []
    for series, series_records in sorted(by_series.items()):
        ordered = sorted(series_records, key=lambda item: item.event_time or item.published_at)
        latest = ordered[-1]
        unit = MACRO_UNITS.get(series, "value")
        name = MACRO_NAMES.get(series, series)
        event_date = (latest.event_time or latest.published_at).date()
        facts.append(
            CompactFact(
                fact_id=f"macro.{series.lower()}.latest",
                modality="macro",
                statement=f"Latest {name} observation was {latest.value:g} {unit} on {event_date}.",
                as_of=latest.available_at.date(),
                source_evidence_ids=[latest.evidence_id],
                value=latest.value,
                unit=unit,
            )
        )
        for label, steps in (("short_change", 1), ("long_change", min(12, len(ordered) - 1))):
            if len(ordered) <= steps or steps == 0:
                continue
            prior = ordered[-1 - steps]
            if series == "CPIAUCSL":
                change = round((latest.value / prior.value - 1) * 100, 10)
                change_unit = "percent"
                calculation = f"({latest.value} / {prior.value} - 1) * 100 = {change}"
            else:
                change = round(latest.value - prior.value, 10)
                change_unit = "percentage points"
                calculation = f"{latest.value} - {prior.value} = {change}"
            facts.append(
                CompactFact(
                    fact_id=f"macro.{series.lower()}.{label}",
                    modality="macro",
                    statement=(
                        f"{name} changed {change:+.3g} {change_unit} from "
                        f"{(prior.event_time or prior.published_at).date()} to {event_date}."
                    ),
                    as_of=latest.available_at.date(),
                    source_evidence_ids=[prior.evidence_id, latest.evidence_id],
                    value=change,
                    unit=change_unit,
                    calculation=calculation,
                )
            )
    return facts


def extract_market_facts(records: list[EvidenceRecord]) -> list[CompactFact]:
    market = [record for record in records if record.modality == "market"]
    by_metric: dict[str, list[EvidenceRecord]] = {}
    for record in market:
        metric = record.vendor_record_id.rsplit(".", 1)[-1]
        by_metric.setdefault(metric, []).append(record)
    facts: list[CompactFact] = []
    snapshot_metrics = ("open", "high", "low", "close", "volume")
    snapshot = {metric: by_metric.get(metric, [None])[-1] for metric in snapshot_metrics}
    if all(snapshot.values()):
        close = snapshot["close"]
        facts.append(
            CompactFact(
                fact_id="market.ohlcv.latest",
                modality="market",
                statement=(
                    f"Latest OHLCV: open ${snapshot['open'].value:.2f}, "
                    f"high ${snapshot['high'].value:.2f}, low ${snapshot['low'].value:.2f}, "
                    f"close ${close.value:.2f}, volume {snapshot['volume'].value:,.0f} shares."
                ),
                as_of=close.event_time.date(),
                source_evidence_ids=[snapshot[key].evidence_id for key in snapshot_metrics],
            )
        )
    for metric in (
        "close_10_ema",
        "close_50_sma",
        "close_200_sma",
        "macd",
        "macds",
        "macdh",
        "rsi",
        "boll",
        "boll_ub",
        "boll_lb",
        "atr",
        "vwma",
    ):
        if metric not in by_metric:
            continue
        record = by_metric[metric][-1]
        facts.append(
            CompactFact(
                fact_id=f"market.{metric}.latest",
                modality="market",
                statement=f"Latest {metric} was {record.value:.4f} {record.unit}.",
                as_of=record.event_time.date(),
                source_evidence_ids=[record.evidence_id],
                value=record.value,
                unit=record.unit,
            )
        )
    closes = sorted(by_metric.get("daily_close", []), key=lambda item: item.event_time)
    if closes:
        latest = closes[-1]
        for horizon in (5, 20):
            if len(closes) <= horizon:
                continue
            prior = closes[-1 - horizon]
            change = round((latest.value / prior.value - 1) * 100, 10)
            facts.append(
                CompactFact(
                    fact_id=f"market.return_{horizon}d",
                    modality="market",
                    statement=(
                        f"Adjusted close changed {change:+.2f}% over the prior "
                        f"{horizon} trading sessions."
                    ),
                    as_of=latest.event_time.date(),
                    source_evidence_ids=[prior.evidence_id, latest.evidence_id],
                    value=change,
                    unit="percent",
                    calculation=f"({latest.value} / {prior.value} - 1) * 100 = {change}",
                )
            )
    return facts


def _document_summary(text: str, modality: str) -> str:
    keywords = ("iphone", "services", "revenue", "margin")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    selected: list[str] = []
    for sentence in sentences:
        normalized = re.sub(r"\s+", " ", sentence).strip()
        lowered = normalized.lower()
        relevant = (
            any(word in lowered for word in keywords)
            if modality == "news"
            else ("apple" in lowered or ("google" in lowered and "search" in lowered))
        )
        if 40 <= len(normalized) <= 500 and relevant:
            selected.append(normalized)
        if len(selected) == 3:
            break
    return " ".join(selected)[:1200]


def extract_document_facts(records: list[EvidenceRecord]) -> list[CompactFact]:
    facts: list[CompactFact] = []
    for record in records:
        if record.modality not in {"news", "regulatory"}:
            continue
        summary = _document_summary(record.fact, record.modality)
        if not summary:
            continue
        facts.append(
            CompactFact(
                fact_id=f"{record.modality}.{record.vendor_record_id}",
                modality=record.modality,
                statement=summary,
                as_of=record.available_at.date(),
                source_evidence_ids=[record.evidence_id],
            )
        )
    return facts


def compact_evidence(bundle: EvidenceBundle, source_sha256: str) -> CompactEvidenceBundle:
    warnings = [
        f"Rejected source {item.get('source', '<unknown>')}: {item.get('reason', '<unknown>')}"
        for item in bundle.rejected
    ]
    fundamentals = [record for record in bundle.records if record.modality == "fundamentals"]
    annuals = [record for record in fundamentals if ".10-k." in record.evidence_id]
    facts: list[CompactFact] = []
    facts.extend(extract_market_facts(bundle.records))
    event_blockers: list[str] = []
    if annuals:
        latest_annual = max(annuals, key=lambda record: record.available_at)
        if bundle.ticker == "AAPL":
            from quant_ai.sec_quarterly import extract_quarterly_facts

            try:
                annual_facts = extract_quarterly_facts(latest_annual, annual=True)
            except (OSError, ValueError):
                # Retain support for legacy text fixtures and unusual old filings.
                annual_facts = extract_apple_annual_facts(latest_annual)
            facts.extend(annual_facts)
        else:
            from quant_ai.sec_quarterly import extract_quarterly_facts

            try:
                facts.extend(extract_quarterly_facts(latest_annual, annual=True))
            except (OSError, ValueError) as exc:
                event_blockers.append(f"Annual extraction failed: {exc}")
    else:
        warnings.append("No annual SEC filing was available for deterministic extraction.")
    facts.extend(extract_macro_facts(bundle.records))
    quarterlies = [record for record in fundamentals if ".10-q." in record.evidence_id]
    if quarterlies:
        from quant_ai.sec_quarterly import extract_quarterly_facts

        quarterly = max(quarterlies, key=lambda record: record.available_at)
        quarterly_is_current = not annuals or quarterly.available_at > latest_annual.available_at
        if not quarterly_is_current:
            quarter_facts = []
            warnings.append(
                f"Skipped {quarterly.evidence_id}: a newer annual filing supersedes it."
            )
        else:
            try:
                quarter_facts = extract_quarterly_facts(quarterly)
            except (OSError, ValueError) as exc:
                quarter_facts = []
                warnings.append(f"Quarterly extraction failed: {quarterly.evidence_id}: {exc}")
        facts.extend(quarter_facts)
        required = (
            "iphone_revenue",
            "services_revenue",
            "greater_china_revenue",
            "total_revenue",
            "eps_diluted",
            "services_gross_margin_pct",
        )
        if bundle.ticker != "AAPL":
            required = ("total_revenue", "net_income", "eps_diluted", "gross_margin_pct")
        missing = [
            metric
            for metric in required
            if not any(f.fact_id.startswith(f"fundamentals.{metric}.") for f in quarter_facts)
        ]
        if missing and quarterly_is_current:
            event_blockers.append("Latest 10-Q lacks quarterly metrics: " + ", ".join(missing))
    earnings = [r for r in fundamentals if ".8-k." in r.evidence_id]
    if earnings:
        latest_earnings = max(earnings, key=lambda record: record.available_at)
        financial_reports = annuals + quarterlies
        if not financial_reports or latest_earnings.available_at > max(
            r.available_at for r in financial_reports
        ):
            from quant_ai.earnings_evidence import extract_earnings

            extracted = []
            for exhibit in bundle.records:
                if (exhibit.source == "SEC EDGAR earnings exhibit"
                        and exhibit.available_at == latest_earnings.available_at):
                    try:
                        candidate = extract_earnings(exhibit)
                        if candidate:
                            extracted.append(candidate)
                    except (OSError, ValueError) as exc:
                        event_blockers.append(f"Earnings numerical extraction failed: {exc}")
            if extracted and all(
                [(f.fact_id, f.value) for f in group]
                == [(f.fact_id, f.value) for f in extracted[0]]
                for group in extracted
            ):
                facts.extend(extracted[0])
            else:
                event_blockers.append(
                    "Earnings announcement postdates latest structured financial filing; "
                    "verified earnings-exhibit numerical extraction is required before inference"
                )
        if not any(
            r.source == "SEC EDGAR earnings exhibit"
            and r.available_at == latest_earnings.available_at
            for r in bundle.records
        ):
            event_blockers.append("Latest earnings 8-K has no captured earnings exhibit")
    document_records = [
        record for record in bundle.records if record.modality in {"news", "regulatory"}
    ]
    document_facts = extract_document_facts(document_records)
    facts.extend(document_facts)
    extracted_documents = {
        fact.source_evidence_ids[0] for fact in document_facts if fact.source_evidence_ids
    }
    missing_documents = [
        record.evidence_id
        for record in document_records
        if record.evidence_id not in extracted_documents
    ]
    if missing_documents:
        warnings.append(
            "No usable text was extracted from documents: " + ", ".join(missing_documents)
        )
        if any(
            r.evidence_id in missing_documents and r.source == "SEC EDGAR earnings exhibit"
            for r in document_records
        ):
            event_blockers.append("Captured earnings exhibit has no usable compact summary")
    known_evidence = {record.evidence_id for record in bundle.records}
    unknown_citations = sorted(
        {
            evidence_id
            for fact in facts
            for evidence_id in fact.source_evidence_ids
            if evidence_id not in known_evidence
        }
    )
    if unknown_citations:
        raise ValueError(f"compact facts cite unknown evidence IDs: {unknown_citations}")
    if len(facts) < 10:
        warnings.append(
            "Compact bundle contains fewer than 10 facts; coverage may be insufficient."
        )
    return CompactEvidenceBundle(
        ticker=bundle.ticker,
        decision_time=bundle.decision_time,
        generated_at=datetime.now(timezone.utc),
        source_bundle_sha256=source_sha256,
        facts=facts,
        warnings=warnings,
        event_coverage_blockers=event_blockers,
        filing_discovery_complete=bundle.filing_discovery_complete,
    )


def extract_file(source: Path, output: Path | None = None) -> Path:
    payload = source.read_bytes()
    bundle = EvidenceBundle.model_validate_json(payload)
    compact = compact_evidence(bundle, hashlib.sha256(payload).hexdigest())
    target = output or source.with_name("evidence_compact.json")
    write_json_atomic(target, compact.model_dump(mode="json"))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract compact, citation-ready evidence")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = extract_file(args.evidence, args.output)
    result = json.loads(output.read_text(encoding="utf-8"))
    print(f"Compact evidence: {output}")
    print(f"Facts: {len(result['facts'])}")
    print(f"Warnings: {result['warnings']}")


if __name__ == "__main__":
    main()
