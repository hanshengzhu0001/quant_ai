"""Strict extraction of NVIDIA quarterly GAAP earnings summary tables."""

import hashlib
import re
from pathlib import Path

from quant_ai.evidence_builder import html_to_text


def extract_nvda_earnings(record):
    from quant_ai.evidence_extractor import CompactFact

    if record.entity_id != "NVDA" or record.source != "SEC EDGAR earnings exhibit":
        return []
    raw = Path(record.raw_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record.payload_sha256:
        raise ValueError("Earnings exhibit raw hash mismatch")
    text = html_to_text(raw)
    # Explicit units, fiscal quarter and first numeric column are required.
    header = re.search(
        r"Q([1-4]) Fiscal (20\d{2}) Summary GAAP "
        r"\(\$ in millions, except earnings per share\) "
        r"Q([1-4]) FY(\d{2})\b", text, re.I
    )
    if not header:
        return []
    quarter, year, column_quarter, column_year = header.groups()
    if quarter != column_quarter or year[-2:] != column_year:
        raise ValueError("Earnings table fiscal period mismatch")
    tail = text[header.end():]
    end = re.search(r"\bNon-GAAP\b", tail, re.I)
    if end is None:
        raise ValueError("Cannot delimit GAAP earnings table")
    table = tail[:end.start()]
    fields = {
        "total_revenue": ("Revenue", "USD million"),
        "gross_margin_pct": ("Gross margin", "percent"),
        "operating_income": ("Operating income", "USD million"),
        "net_income": ("Net income", "USD million"),
        "eps_diluted": ("Diluted earnings per share", "USD/share"),
    }
    facts = []
    for metric, (label, unit) in fields.items():
        matches = re.findall(
            r"\b" + label + r"\s+\$?\s*(\(?-?[\d,]+(?:\.\d+)?\)?)"
            + (r"\s*%" if unit == "percent" else r"(?=\s|$)"), table, re.I
        )
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous GAAP earnings field: {metric}")
        number = matches[0].replace(",", "")
        value = -float(number[1:-1]) if number.startswith("(") else float(number)
        if metric == "total_revenue" and value <= 0:
            raise ValueError("Invalid GAAP revenue")
        if metric == "gross_margin_pct" and not 0 <= value <= 100:
            raise ValueError("Invalid GAAP gross margin")
        facts.append(CompactFact(
            fact_id=f"fundamentals.{metric}.fy{year}.q{quarter}.earnings",
            modality="fundamentals",
            statement=f"FY{year} Q{quarter} GAAP {label}: {value:g} {unit}, "
                      "as reported in the earnings release (not split-restated).",
            as_of=record.available_at.date(),
            source_evidence_ids=[record.evidence_id],
            value=value,
            unit=unit,
        ))
    return facts
