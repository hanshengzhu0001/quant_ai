from quant_ai.evidence_extractor import CompactEvidenceBundle, CompactFact
from quant_ai.gemini_batch import audit_decision_support, preflight_compact
from quant_ai.grounded_workflow import CitedClaim, TradeDecision


def test_preflight_records_period_and_sources(tmp_path) -> None:
    facts = [
        CompactFact(
            fact_id=f"market.metric{i}",
            modality="market",
            statement="market",
            as_of="2024-11-07",
            source_evidence_ids=[f"raw.market.{i}"],
        )
        for i in range(8)
    ]
    facts.append(
        CompactFact(
            fact_id="market.close_50_sma.latest",
            modality="market",
            statement="trend",
            as_of="2024-11-07",
            source_evidence_ids=["raw.market.sma"],
        )
    )
    for name in ("iphone_revenue", "services_revenue", "services_margin", "china"):
        facts.append(
            CompactFact(
                fact_id=f"fundamentals.{name}.fy2024",
                modality="fundamentals",
                statement="fundamental",
                as_of="2024-11-01",
                source_evidence_ids=["sec.10k"],
            )
        )
    for index in range(4):
        facts.append(
            CompactFact(
                fact_id=f"macro.metric{index}",
                modality="macro",
                statement="macro",
                as_of="2024-11-06",
                source_evidence_ids=[f"fred.{index}"],
            )
        )
    facts.append(
        CompactFact(
            fact_id="regulatory.eu",
            modality="regulatory",
            statement="regulatory",
            as_of="2024-04-29",
            source_evidence_ids=["eu.page"],
        )
    )
    bundle = CompactEvidenceBundle(
        ticker="AAPL",
        decision_time="2024-11-07T16:00:00-05:00",
        generated_at="2026-09-16T00:00:00Z",
        source_bundle_sha256="source",
        facts=facts,
    )
    path = tmp_path / "evidence_compact.json"
    path.write_text(bundle.model_dump_json())
    report = preflight_compact(path, bundle.decision_time.date())
    assert report["fiscal_years"] == [2024]
    assert report["coverage"]["eligible_for_paid_prediction"] is True
    assert report["fundamental_sources"][0]["source_evidence_ids"] == ["sec.10k"]


def test_audit_rejects_unsupported_regulatory_severity() -> None:
    bundle = CompactEvidenceBundle(
        ticker="AAPL",
        decision_time="2024-11-07T16:00:00-05:00",
        generated_at="2026-09-16T00:00:00Z",
        source_bundle_sha256="source",
        facts=[
            CompactFact(
                fact_id="regulatory.eu",
                modality="regulatory",
                statement="The Commission opened an investigation into compliance.",
                as_of="2024-04-29",
                source_evidence_ids=["eu.page"],
            )
        ],
    )
    decision = TradeDecision(
        action="SELL",
        confidence=0.75,
        horizon_trading_days=7,
        position_size_fraction=0.5,
        thesis="Bearish.",
        claims=[
            CitedClaim(
                text="The investigation creates severe monetization risk.",
                direction="bearish",
                evidence_fact_ids=["regulatory.eu"],
            )
        ],
        invalidation=CitedClaim(
            text="The investigation closes.",
            direction="bullish",
            evidence_fact_ids=["regulatory.eu"],
        ),
    )
    audit = audit_decision_support(decision, bundle)
    assert audit["valid_for_aggregation"] is False
    assert audit["findings"][0]["code"] == "UNSUPPORTED_REGULATORY_STRENGTH"
