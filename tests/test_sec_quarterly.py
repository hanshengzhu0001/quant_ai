import hashlib
from datetime import datetime

from quant_ai.evidence_builder import EvidenceBundle, EvidenceRecord, discover_sec_filings
from quant_ai.evidence_extractor import compact_evidence
from quant_ai.sec_quarterly import quarterly_metrics


def test_nested_date_keeps_outer_and_inner_facts():
    from quant_ai.sec_quarterly import InlineFiling

    payload = filing_html().replace(
        b"March 29, 2025",
        b'March 29, <ix:nonNumeric name="dei:DocumentFiscalYearFocus">2025</ix:nonNumeric>',
    )
    assert quarterly_metrics(payload)[0] == "fy2025.q2"
    facts = InlineFiling(payload.decode()).facts
    assert any(f["text"] == "March 29, 2025" for f in facts)


def test_units_resolve_definitions_not_identifier_spelling():
    payload = filing_html().replace(b'unitRef="usd"', b'unitRef="U_Dollars"')
    payload = payload.replace(b'unitRef="usdPerShare"', b'unitRef="U_DollarsShare"')
    units = (
        b'<xbrli:unit id="U_Dollars"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        b'<xbrli:unit id="U_DollarsShare"><xbrli:divide><xbrli:unitNumerator>'
        b'<xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>'
        b'<xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure>'
        b'</xbrli:unitDenominator></xbrli:divide></xbrli:unit>'
    )
    metrics = {m["metric"]: m["value"] for m in quarterly_metrics(units + payload)[1]}
    assert metrics["total_revenue"] == 95000
    assert metrics["eps_diluted"] == 1.65
    assert not quarterly_metrics(units.replace(b"iso4217:USD", b"iso4217:EUR") + payload)[1]


def test_earnings_exhibit_labels_with_nonstandard_filenames():
    from quant_ai.evidence_builder import earnings_exhibit_links

    payload = b'''<a href="q2fy25pr.htm"><span>99.1</span></a>
    <a href="q2fy25cfocommentary.htm">99.2</a>
    <a href="unrelated.htm">Other</a><a href="ex99.htm">Release</a>'''
    assert earnings_exhibit_links(payload) == [
        "ex99.htm", "q2fy25cfocommentary.htm", "q2fy25pr.htm"
    ]


def filing_html():
    def context(name, start, end, member=""):
        dimension = f"<xbrldi:explicitMember>{member}</xbrldi:explicitMember>" if member else ""
        return (
            f'<xbrli:context id="{name}">{dimension}'
            f"<xbrli:startDate>{start}</xbrli:startDate>"
            f"<xbrli:endDate>{end}</xbrli:endDate></xbrli:context>"
        )

    def value(ctx, concept, amount, scale="6", unit="usd"):
        return (
            f'<ix:nonFraction contextRef="{ctx}" name="us-gaap:{concept}" '
            f'unitRef="{unit}" scale="{scale}">{amount}</ix:nonFraction>'
        )

    html = "".join(
        f'<ix:nonNumeric name="dei:{k}">{v}</ix:nonNumeric>'
        for k, v in {
            "DocumentFiscalYearFocus": "2025",
            "DocumentFiscalPeriodFocus": "Q2",
            "DocumentPeriodEndDate": "March 29, 2025",
        }.items()
    )
    revenue = "RevenueFromContractWithCustomerExcludingAssessedTax"
    for name, member, amount in [
        ("phone", "aapl:IPhoneMember", 46000),
        ("services", "us-gaap:ServiceMember", 26000),
        ("china", "aapl:GreaterChinaSegmentMember", 16000),
        ("total", "", 95000),
    ]:
        html += context(name, "2024-12-29", "2025-03-29", member)
        html += value(name, revenue, amount)
    html += value("services", "CostOfGoodsAndServicesSold", 6500)
    html += value("total", "EarningsPerShareDiluted", 1.65, "0", "usdPerShare")
    html += context("ytd", "2024-09-29", "2025-03-29", "aapl:IPhoneMember")
    html += value("ytd", revenue, 115000)
    html += context("prior", "2023-12-31", "2024-03-30", "aapl:IPhoneMember")
    html += value("prior", revenue, 45000)
    return html.encode()


def test_quarter_not_ytd_and_computed_service_margin():
    period, metrics = quarterly_metrics(filing_html())
    assert period == "fy2025.q2"
    metrics = {item["metric"]: item for item in metrics}
    assert metrics["iphone_revenue"]["value"] == 46000
    assert metrics["iphone_revenue"]["prior"] == 45000
    assert metrics["services_gross_margin_pct"]["value"] == 75
    assert metrics["greater_china_revenue"]["value"] == 16000
    assert metrics["eps_diluted"]["value"] == 1.65


def test_generic_annual_duration_and_fiscal_period():
    payload = filing_html().replace(b">Q2<", b">FY<")
    payload = payload.replace(b"2024-12-29", b"2024-03-31")
    period, metrics = quarterly_metrics(payload, annual=True)
    assert period == "fy2025"
    annual_metrics = {m["metric"]: m["value"] for m in metrics}
    assert annual_metrics["total_revenue"] == 95000
    assert annual_metrics["iphone_revenue"] == 46000
    assert annual_metrics["services_gross_margin_pct"] == 75
    # Annual contexts must not sneak into quarterly extraction.
    import pytest

    with pytest.raises(ValueError):
        quarterly_metrics(payload)


def test_compaction_uses_quarter_and_blocks_missing_raw(tmp_path):
    payload = filing_html()
    raw = tmp_path / "filing.htm"
    raw.write_bytes(payload)
    record = EvidenceRecord(
        evidence_id="sec.AAPL.10-q.test",
        entity_id="AAPL",
        modality="fundamentals",
        fact="Quarterly filing",
        published_at="2025-05-02T10:00:00Z",
        available_at="2025-05-02T10:00:00Z",
        fetched_at="2026-09-19T00:00:00Z",
        source="SEC EDGAR",
        source_url="https://www.sec.gov/test",
        vendor_record_id="test",
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        raw_path=str(raw),
    )
    bundle = EvidenceBundle(
        ticker="AAPL",
        decision_time="2025-05-08T16:00:00-04:00",
        generated_at="2026-09-19T00:00:00Z",
        records=[record],
        filing_discovery_complete=True,
    )
    compact = compact_evidence(bundle, "hash")
    assert not compact.event_coverage_blockers
    assert any(f.fact_id == "fundamentals.iphone_revenue.fy2025.q2" for f in compact.facts)
    raw.write_bytes(b"changed")
    assert compact_evidence(bundle, "hash").event_coverage_blockers


def test_newer_annual_supersedes_old_quarter(tmp_path):
    payload = filing_html()
    raw = tmp_path / "filing.htm"
    raw.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    quarterly = EvidenceRecord(
        evidence_id="sec.AAPL.10-q.old",
        entity_id="AAPL",
        modality="fundamentals",
        fact="Quarterly filing",
        published_at="2024-08-01T22:00:00Z",
        available_at="2024-08-01T22:00:00Z",
        fetched_at="2026-09-19T00:00:00Z",
        source="SEC EDGAR",
        source_url="https://www.sec.gov/quarter",
        vendor_record_id="old-quarter",
        payload_sha256=digest,
        raw_path=str(raw),
    )
    annual = quarterly.model_copy(
        update={
            "evidence_id": "sec.AAPL.10-k.new",
            "fact": "Apple Inc. 2024 Form 10-K",
            "published_at": datetime.fromisoformat("2024-11-01T10:00:00+00:00"),
            "available_at": datetime.fromisoformat("2024-11-01T10:00:00+00:00"),
            "source_url": "https://www.sec.gov/annual",
            "vendor_record_id": "new-annual",
        }
    )
    bundle = EvidenceBundle(
        ticker="AAPL",
        decision_time="2025-01-23T16:00:00-05:00",
        generated_at="2026-09-19T00:00:00Z",
        records=[quarterly, annual],
        filing_discovery_complete=True,
    )

    compact = compact_evidence(bundle, "hash")

    assert not any(".q2" in fact.fact_id for fact in compact.facts)
    assert any("supersedes" in warning for warning in compact.warnings)
    assert not compact.event_coverage_blockers


def test_earnings_without_structured_filing_cannot_pass_on_annual_counts():
    record = EvidenceRecord(
        evidence_id="sec.AAPL.8-k.test",
        entity_id="AAPL",
        modality="fundamentals",
        fact="Item 2.02 earnings release",
        published_at="2025-01-30T21:30:00Z",
        available_at="2025-01-30T21:30:00Z",
        fetched_at="2026-09-19T00:00:00Z",
        source="SEC EDGAR",
        source_url="https://www.sec.gov/test",
        vendor_record_id="test",
        payload_sha256="hash",
        raw_path="/not-used",
    )
    bundle = EvidenceBundle(
        ticker="AAPL",
        decision_time="2025-01-30T22:00:00Z",
        generated_at="2026-09-19T00:00:00Z",
        records=[record],
        filing_discovery_complete=True,
    )
    blockers = compact_evidence(bundle, "hash").event_coverage_blockers
    assert any("postdates" in b for b in blockers)
    assert any("no captured earnings exhibit" in b for b in blockers)


def test_discovery_merges_shards_and_respects_intraday_acceptance():
    def table(accessions, times, forms, items):
        return {
            "accessionNumber": accessions,
            "acceptanceDateTime": times,
            "form": forms,
            "items": items,
            "filingDate": ["2025-01-30"] * len(forms),
            "primaryDocument": ["filing.htm"] * len(forms),
        }

    import json

    class Cache:
        def fetch(self, url, **kwargs):
            return json.dumps(
                table(
                    ["old-quarter", "earnings", "unrelated"],
                    ["2024-08-01T22:00:00Z", "2025-01-30T21:30:00Z", "2025-01-30T20:00:00Z"],
                    ["10-Q", "8-K", "8-K"],
                    ["", "2.02,9.01", "5.02"],
                )
            ).encode(), {}

    submissions = {
        "filings": {
            "recent": table(["new-quarter"], ["2025-01-31T11:01:27Z"], ["10-Q"], [""]),
            "files": [{"name": "history.json", "filingFrom": "2024-01-01"}],
        }
    }
    before = discover_sec_filings(
        submissions,
        Cache(),
        {},
        datetime.fromisoformat("2025-01-30T21:00:00+00:00"),
        {"10-Q", "8-K"},
    )
    after = discover_sec_filings(
        submissions,
        Cache(),
        {},
        datetime.fromisoformat("2025-02-06T21:00:00+00:00"),
        {"10-Q", "8-K"},
    )
    assert {f["accessionNumber"] for f in before} == {"old-quarter"}
    assert {f["accessionNumber"] for f in after} == {"new-quarter", "earnings"}
