from datetime import datetime, timezone

from quant_ai.evidence_builder import EvidenceBundle, EvidenceRecord
from quant_ai.evidence_extractor import (
    compact_evidence,
    extract_apple_annual_facts,
    extract_macro_facts,
    extract_market_facts,
)


def record(**updates):
    values = {
        "evidence_id": "sec.AAPL.10-k.sample",
        "entity_id": "AAPL",
        "modality": "fundamentals",
        "fact": "",
        "published_at": "2024-11-01T10:00:00Z",
        "available_at": "2024-11-01T10:00:00Z",
        "fetched_at": "2026-09-16T00:00:00Z",
        "source": "test",
        "source_url": "https://example.com",
        "vendor_record_id": "sample",
        "payload_sha256": "abc",
        "raw_path": "/raw/sample",
    }
    values.update(updates)
    return EvidenceRecord(**values)


def test_extracts_apple_sales_and_margin_with_citations() -> None:
    filing = record(
        fact=(
            "2024 Change 2023 Change 2022 "
            "iPhone $ 201,183 — % $ 200,583 (2) % $ 205,489 "
            "Mac 29,984 2 % 29,357 (27) % 40,177 "
            "iPad 26,694 (6) % 28,300 (3) % 29,292 "
            "Wearables, Home and Accessories 37,005 (7) % 39,845 (3) % 41,241 "
            "Services (1) 96,169 13 % 85,200 9 % 78,129 "
            "Gross margin: Products $ 109,633 $ 108,803 $ 114,728 "
            "Services 71,050 60,345 56,054 Total gross margin $ 180,683 "
            "Gross margin percentage: Products 37.2 % 36.5 % 36.3 % "
            "Services 73.9 % 70.8 % 71.7 % "
            "Greater China 66,952 (8) % 72,559 (2) % 74,200"
        )
    )
    facts = {fact.fact_id: fact for fact in extract_apple_annual_facts(filing)}
    assert facts["fundamentals.iphone_revenue.fy2024"].value == 201183
    assert facts["fundamentals.services_revenue.fy2024"].value == 96169
    assert facts["fundamentals.services_gross_margin_pct.fy2024"].value == 73.9
    assert facts["fundamentals.greater_china_revenue.fy2024"].value == 66952
    assert all(fact.source_evidence_ids == [filing.evidence_id] for fact in facts.values())


def test_annual_fact_ids_follow_filing_period() -> None:
    filing = record(
        available_at="2025-10-31T10:00:00Z",
        published_at="2025-10-31T10:00:00Z",
        fact=(
            "Apple Inc. 2025 Form 10-K "
            "iPhone $ 210,000 4 % $ 201,183 "
            "Services (1) 108,000 12 % 96,169 "
            "Greater China 65,000 (3) % 66,952"
        ),
    )
    facts = {fact.fact_id: fact for fact in extract_apple_annual_facts(filing)}
    assert "fundamentals.iphone_revenue.fy2025" in facts
    assert "FY2025" in facts["fundamentals.iphone_revenue.fy2025"].statement
    assert "FY2024" in facts["fundamentals.iphone_revenue.fy2025"].statement


def test_macro_history_becomes_latest_and_changes() -> None:
    records = [
        record(
            evidence_id=f"fred.UNRATE.2024-{month:02d}-01.vintage",
            entity_id="UNRATE",
            modality="macro",
            fact="unemployment",
            event_time=f"2024-{month:02d}-01T00:00:00Z",
            value=value,
        )
        for month, value in ((10, 4.1), (11, 4.2), (12, 4.1))
    ]
    facts = {fact.fact_id: fact for fact in extract_macro_facts(records)}
    assert facts["macro.unrate.latest"].value == 4.1
    assert facts["macro.unrate.short_change"].value == -0.1
    assert facts["macro.unrate.short_change"].unit == "percentage points"
    assert len(facts["macro.unrate.long_change"].source_evidence_ids) == 2


def test_cpi_changes_are_percent_not_index_points() -> None:
    records = [
        record(
            evidence_id=f"fred.CPIAUCSL.{year}.vintage",
            entity_id="CPIAUCSL",
            modality="macro",
            fact="cpi",
            event_time=f"{year}-11-01T00:00:00Z",
            value=value,
        )
        for year, value in (("2023", 300.0), ("2024", 309.0))
    ]
    facts = {fact.fact_id: fact for fact in extract_macro_facts(records)}
    assert facts["macro.cpiaucsl.short_change"].value == 3.0
    assert facts["macro.cpiaucsl.short_change"].unit == "percent"


def test_market_snapshot_and_returns_are_compacted() -> None:
    market_records = []
    for day, close in ((1, 100.0), (2, 101.0), (3, 102.0), (4, 103.0), (5, 104.0), (6, 105.0)):
        market_records.append(
            record(
                evidence_id=f"market.AAPL.2025-01-{day:02d}.daily_close",
                entity_id="AAPL",
                modality="market",
                fact="close",
                event_time=f"2025-01-{day:02d}T16:00:00-05:00",
                vendor_record_id=f"AAPL.2025-01-{day:02d}.daily_close",
                value=close,
                unit="USD",
            )
        )
    for metric, value, unit in (
        ("open", 104.0, "USD"),
        ("high", 106.0, "USD"),
        ("low", 103.0, "USD"),
        ("close", 105.0, "USD"),
        ("volume", 1000.0, "shares"),
        ("rsi", 45.0, "index"),
    ):
        market_records.append(
            record(
                evidence_id=f"market.AAPL.2025-01-06.{metric}",
                entity_id="AAPL",
                modality="market",
                fact=metric,
                event_time="2025-01-06T16:00:00-05:00",
                vendor_record_id=f"AAPL.2025-01-06.{metric}",
                value=value,
                unit=unit,
            )
        )
    facts = {fact.fact_id: fact for fact in extract_market_facts(market_records)}
    assert facts["market.ohlcv.latest"].source_evidence_ids[-1].endswith("volume")
    assert facts["market.rsi.latest"].value == 45.0
    assert facts["market.return_5d"].value == 5.0


def test_empty_document_is_warned_and_not_used() -> None:
    filing = record(fact="iPhone $ 201,183 — % $ 200,583")
    empty_document = record(
        evidence_id="document.doj",
        modality="regulatory",
        fact="Title only",
        vendor_record_id="doj",
    )
    bundle = EvidenceBundle(
        ticker="AAPL",
        decision_time="2025-01-10T16:00:00-05:00",
        generated_at=datetime.now(timezone.utc),
        records=[filing, empty_document],
    )
    compact = compact_evidence(bundle, "hash")
    assert all(fact.source_evidence_ids != ["document.doj"] for fact in compact.facts)
    assert "document.doj" in compact.warnings[0]
