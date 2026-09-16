from quant_ai.evidence_extractor import CompactEvidenceBundle, CompactFact
from quant_ai.evidence_quality import audit_evidence_coverage


def fact(fact_id, modality, as_of="2025-01-10"):
    return CompactFact(
        fact_id=fact_id,
        modality=modality,
        statement="known fact",
        as_of=as_of,
        source_evidence_ids=["source"],
    )


def bundle(facts):
    return CompactEvidenceBundle(
        ticker="AAPL",
        decision_time="2025-01-10T16:00:00-05:00",
        generated_at="2025-01-10T21:01:00Z",
        source_bundle_sha256="hash",
        facts=facts,
    )


def sufficient_facts():
    facts = [
        fact("fundamentals.iphone_revenue.fy2024", "fundamentals", "2024-11-01"),
        fact("fundamentals.services_revenue.fy2024", "fundamentals", "2024-11-01"),
        fact("fundamentals.services_margin.fy2024", "fundamentals", "2024-11-01"),
        fact("fundamentals.china.fy2024", "fundamentals", "2024-11-01"),
        fact("news.apple", "news", "2024-11-01"),
    ]
    facts += [fact(f"market.metric{i}", "market") for i in range(8)]
    facts.append(fact("market.close_50_sma.latest", "market"))
    facts += [fact(f"macro.metric{i}", "macro", "2025-01-09") for i in range(4)]
    return facts


def test_sufficient_evidence_passes_paid_gate() -> None:
    report = audit_evidence_coverage(bundle(sufficient_facts()))
    assert report["eligible_for_paid_prediction"] is True
    assert report["blockers"] == []


def test_future_and_missing_topics_block_paid_gate() -> None:
    report = audit_evidence_coverage(
        bundle([fact("market.future", "market", "2025-01-11")])
    )
    assert report["eligible_for_paid_prediction"] is False
    assert any("after decision_time" in blocker for blocker in report["blockers"])
    assert any("Required topic is absent" in blocker for blocker in report["blockers"])
