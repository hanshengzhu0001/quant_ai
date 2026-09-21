"""Apple quarterly metrics from the original inline XBRL, with exact periods.

Only 70–105-day duration contexts are accepted: six/nine-month YTD figures
must never be silently presented as a quarter. Unknown dimensions are omitted.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path


class InlineFiling(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.contexts: dict[str, dict] = {}
        self.facts: list[dict] = []
        self.context: dict | None = None
        self.captures: list[tuple[str, dict, list[str]]] = []
        self.units: dict[str, dict[str, list[str]]] = {}
        self.unit = None
        self.unit_side = "numerator"
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "xbrli:unit":
            self.unit = {"numerator": [], "denominator": []}
            self.units[attrs["id"]] = self.unit
            self.unit_side = "numerator"
        if tag == "xbrli:unitdenominator":
            self.unit_side = "denominator"
        if tag == "xbrli:context":
            self.context = {"members": []}
            self.contexts[attrs["id"]] = self.context
        if tag in {
            "xbrli:startdate",
            "xbrli:enddate",
            "xbrldi:explicitmember",
            "ix:nonfraction",
            "ix:nonnumeric",
            "xbrli:measure",
        }:
            self.captures.append((tag, attrs, []))

    def handle_data(self, text):
        for capture in self.captures:
            capture[2].append(text)

    def handle_endtag(self, tag):
        if self.captures and self.captures[-1][0] == tag:
            _, attrs, parts = self.captures.pop()
            value = "".join(parts).strip()
            if tag == "xbrli:measure" and self.unit is not None:
                self.unit[self.unit_side].append(value.split(":")[-1].lower())
            elif tag.startswith("ix:"):
                self.facts.append({**attrs, "text": value})
            elif self.context is not None:
                if tag == "xbrldi:explicitmember":
                    self.context["members"].append(value.split(":")[-1].lower())
                else:
                    self.context[tag.split(":")[-1]] = value
        if tag == "xbrli:unit":
            self.unit = None
        if tag == "xbrli:unitdenominator":
            self.unit_side = "numerator"
        if tag == "xbrli:context":
            self.context = None


def quarterly_metrics(
    payload: bytes, *, annual: bool = False, generic: bool = False
) -> tuple[str, list[dict]]:
    filing = InlineFiling(payload.decode("utf-8"))
    focus = {f.get("name", "").split(":")[-1]: f["text"] for f in filing.facts}
    year = focus.get("DocumentFiscalYearFocus", "")
    quarter = focus.get("DocumentFiscalPeriodFocus", "")
    end = focus.get("DocumentPeriodEndDate", "")
    allowed = {"FY"} if annual else {"Q1", "Q2", "Q3"}
    if not re.fullmatch(r"20\d{2}", year) or quarter not in allowed:
        raise ValueError("Quarterly fiscal year/period metadata missing or unsupported")
    try:
        period_end = date.fromisoformat(end)
    except ValueError:
        period_end = datetime.strptime(re.sub(r"\s+", " ", end), "%B %d, %Y").date()
    end = period_end.isoformat()
    values: dict[tuple[str, str], set[float]] = {}
    members = {
        "iphonemember": "iphone",
        "macmember": "mac",
        "ipadmember": "ipad",
        "wearableshomeandaccessoriesmember": "wearables",
        "servicemember": "services",
        "servicesmember": "services",
        "greaterchinamember": "greater_china",
        "greaterchinasegmentmember": "greater_china",
    }
    for fact in filing.facts:
        ctx = filing.contexts.get(fact.get("contextref"), {})
        if not ctx.get("startdate") or not ctx.get("enddate"):
            continue
        start, finish = date.fromisoformat(ctx["startdate"]), date.fromisoformat(ctx["enddate"])
        minimum, maximum = (350, 380) if annual else (70, 105)
        if not minimum <= (finish - start).days <= maximum:
            continue
        age = (period_end - finish).days
        period = "current" if age == 0 else "prior" if 350 <= age <= 380 else None
        if period is None:
            continue
        dims = ctx["members"]
        segment = members.get(dims[0]) if len(dims) == 1 else None
        name = fact.get("name", "").split(":")[-1]
        metric = None
        if name in {
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
        }:
            metric = f"{segment}_revenue" if segment else "total_revenue" if not dims else None
        elif name == "GrossProfit":
            metric = (
                "services_gross_margin"
                if segment == "services"
                else ("gross_profit" if not dims else None)
            )
        elif name == "CostOfGoodsAndServicesSold" and segment == "services":
            metric = "services_cost"
        elif generic and name in {"CostOfRevenue", "CostOfGoodsAndServicesSold"} and not dims:
            metric = "total_cost"
        elif generic and name == "OperatingIncomeLoss" and not dims:
            metric = "operating_income"
        elif name in {"NetIncomeLoss", "EarningsPerShareDiluted"} and not dims:
            metric = "net_income" if name == "NetIncomeLoss" else "eps_diluted"
        unit_id = fact.get("unitref", "")
        unit = filing.units.get(unit_id)
        expected_denominator = ["shares"] if metric == "eps_diluted" else []
        valid_unit = (
            unit == {"numerator": ["usd"], "denominator": expected_denominator}
            if unit is not None
            else unit_id.lower() == ("usdpershare" if metric == "eps_diluted" else "usd")
        )
        if metric is None or not valid_unit:
            continue
        try:
            raw = fact["text"].replace(",", "").replace("−", "-").replace("—", "0")
            value = float(raw) * 10 ** int(fact.get("scale", 0))
            if fact.get("sign") == "-":
                value = -value
        except ValueError:
            continue
        if metric != "eps_diluted":
            value /= 1_000_000
        values.setdefault((metric, period), set()).add(value)
    # Repeated tags are common; conflicting values must not be picked arbitrarily.
    clean = {key: next(iter(v)) for key, v in values.items() if len(v) == 1}
    for period in ("current", "prior"):
        if ("gross_profit", period) not in clean and ("total_cost", period) in clean:
            if ("total_revenue", period) in clean:
                clean[("gross_profit", period)] = (
                    clean[("total_revenue", period)] - clean[("total_cost", period)]
                )
        revenue = clean.get(("services_revenue", period))
        cost = clean.get(("services_cost", period))
        if revenue is not None and cost is not None:
            clean[("services_gross_margin", period)] = revenue - cost
        for margin, profit, revenue in (
            ("services_gross_margin_pct", "services_gross_margin", "services_revenue"),
            ("gross_margin_pct", "gross_profit", "total_revenue"),
        ):
            if (profit, period) in clean and clean.get((revenue, period), 0) > 0:
                clean[(margin, period)] = clean[(profit, period)] / clean[(revenue, period)] * 100
    results = []
    for metric, period in sorted(clean):
        if period != "current":
            continue
        if metric == "services_cost":
            continue
        value = clean[(metric, period)]
        prior = clean.get((metric, "prior"))
        unit = (
            "percent"
            if metric.endswith("_pct")
            else ("USD/share" if metric == "eps_diluted" else "USD million")
        )
        results.append(
            {"metric": metric, "value": value, "prior": prior, "unit": unit, "period_end": end}
        )
    return (f"fy{year}" if annual else f"fy{year}.{quarter.lower()}"), results


def extract_quarterly_facts(record, *, annual: bool = False):
    from quant_ai.evidence_extractor import CompactFact

    payload = Path(record.raw_path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != record.payload_sha256:
        raise ValueError("Raw quarterly filing hash mismatch")
    period, metrics = quarterly_metrics(payload, annual=annual, generic=record.entity_id != "AAPL")
    facts = []
    for item in metrics:
        comparison = ""
        if item["prior"] is not None:
            comparison = f" versus {item['prior']:,.2f} in the prior-year " + (
                "year" if annual else "quarter"
            )
        facts.append(
            CompactFact(
                fact_id=f"fundamentals.{item['metric']}.{period}",
                modality="fundamentals",
                statement=(
                    f"{period.upper()} ({'year' if annual else 'quarter'} "
                    f"ended {item['period_end']}) "
                    f"{item['metric'].replace('_', ' ')}: {item['value']:,.2f} "
                    f"{item['unit']}{comparison}."
                ),
                as_of=record.available_at.date(),
                source_evidence_ids=[record.evidence_id],
                value=item["value"],
                unit=item["unit"],
            )
        )
    return facts
