"""Strict extraction of NVIDIA quarterly GAAP earnings summary tables."""

import hashlib
import re
from datetime import date, datetime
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


def extract_msft_earnings(record):
    from quant_ai.evidence_extractor import CompactFact

    if record.entity_id != "MSFT" or record.source != "SEC EDGAR earnings exhibit":
        return []
    raw = Path(record.raw_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record.payload_sha256:
        raise ValueError("Earnings exhibit raw hash mismatch")
    text = html_to_text(raw)
    start = re.search(
        r"\bINCOME STATEMENTS \(In millions, except per share amounts\) "
        r"\(Unaudited\) Three Months Ended (January|February|March|April|May|June|"
        r"July|August|September|October|November|December) (\d{1,2}), "
        r"Twelve Months Ended \1 \2, (20\d{2}) (20\d{2}) \3 \4\b",
        text, re.I,
    )
    if start is None:
        return []
    end = re.search(r"\bCOMPREHENSIVE INCOME STATEMENTS\b", text[start.end():], re.I)
    if end is None:
        raise ValueError("Cannot delimit Microsoft GAAP income statement")
    table = text[start.end():start.end() + end.start()]
    month = datetime.strptime(start.group(1), "%B").month
    day = int(start.group(2))
    calendar_year = int(start.group(3))
    quarter_by_month = {9: 1, 12: 2, 3: 3, 6: 4}
    if month not in quarter_by_month or day < 27:
        raise ValueError("Unsupported Microsoft fiscal quarter end")
    fiscal_year = calendar_year + (1 if month in {9, 12} else 0)
    quarter = quarter_by_month[month]

    def current(label: str) -> float:
        matches = re.findall(
            r"\b" + label + r"\s+\$?\s*(\(?-?[\d,]+(?:\.\d+)?\)?)(?=\s|$)",
            table, re.I,
        )
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous Microsoft GAAP field: {label}")
        number = matches[0].replace(",", "")
        return -float(number[1:-1]) if number.startswith("(") else float(number)

    revenue = current("Total revenue")
    gross_profit = current("Gross margin")
    eps = re.findall(
        r"Earnings per share:\s+Basic\s+\$?[-\d,.()]+\s+\$?[-\d,.()]+\s+"
        r"\$?[-\d,.()]+\s+\$?[-\d,.()]+\s+Diluted\s+\$?\s*"
        r"(\(?-?[\d,]+(?:\.\d+)?\)?)",
        table, re.I,
    )
    if len(eps) != 1:
        raise ValueError("Missing or ambiguous Microsoft GAAP field: diluted EPS")
    values = {
        "total_revenue": (revenue, "USD million"),
        "gross_margin_pct": (gross_profit / revenue * 100, "percent"),
        "operating_income": (current("Operating income"), "USD million"),
        "net_income": (current("Net income"), "USD million"),
        "eps_diluted": (float(eps[0].replace(",", "")), "USD/share"),
    }
    if revenue <= 0 or not 0 <= values["gross_margin_pct"][0] <= 100:
        raise ValueError("Invalid Microsoft GAAP earnings values")
    period_end = date(calendar_year, month, day)
    return [
        CompactFact(
            fact_id=f"fundamentals.{metric}.fy{fiscal_year}.q{quarter}.earnings",
            modality="fundamentals",
            statement=(
                f"FY{fiscal_year} Q{quarter} ended {period_end} GAAP "
                f"{metric.replace('_', ' ')}: {value:.6g} {unit}, from the unaudited "
                "quarterly income statement."
            ),
            as_of=record.available_at.date(),
            source_evidence_ids=[record.evidence_id], value=value, unit=unit,
        )
        for metric, (value, unit) in values.items()
    ]


def extract_earnings(record):
    extractors = {"NVDA": extract_nvda_earnings, "MSFT": extract_msft_earnings}
    extractor = extractors.get(record.entity_id)
    return extractor(record) if extractor else []
