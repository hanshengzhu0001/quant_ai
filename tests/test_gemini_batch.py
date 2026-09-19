from quant_ai.evidence_extractor import CompactEvidenceBundle, CompactFact
from quant_ai.gemini_batch import audit_decision_support, preflight_compact
from quant_ai.grounded_workflow import (
    ActionProbabilities,
    CitedClaim,
    ModalityContribution,
    TradeDecision,
)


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
        filing_discovery_complete=True,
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


def test_v3_audit_requires_every_modality_including_sentiment_abstention() -> None:
    bundle = CompactEvidenceBundle(
        ticker="AAPL",
        decision_time="2024-12-13T16:00:00-05:00",
        generated_at="2026-09-19T00:00:00Z",
        source_bundle_sha256="source",
        facts=[
            CompactFact(
                fact_id="market.return_5d",
                modality="market",
                statement="Price rose.",
                as_of="2024-12-13",
                source_evidence_ids=["market.raw"],
            ),
            CompactFact(
                fact_id="macro.rate",
                modality="macro",
                statement="Rates were known.",
                as_of="2024-12-12",
                source_evidence_ids=["fred.raw"],
            ),
        ],
    )
    claim = CitedClaim(
        text="Price rose.", direction="bullish", evidence_fact_ids=["market.return_5d"]
    )
    decision = TradeDecision(
        action="BUY",
        confidence=0.7,
        horizon_trading_days=7,
        position_size_fraction=0.5,
        thesis="Bullish.",
        claims=[claim],
        invalidation=claim,
        action_probabilities=ActionProbabilities(buy=0.7, hold=0.2, sell=0.1),
        modality_contributions=[
            ModalityContribution(
                modality="market",
                direction="bullish",
                weight=1.0,
                rationale="Trend.",
                evidence_fact_ids=["market.return_5d"],
            )
        ],
    )
    audit = audit_decision_support(decision, bundle)
    assert audit["valid_for_aggregation"] is False
    assert audit["findings"][0]["code"] == "MISSING_MODALITY_CONTRIBUTION"
    assert "macro" in audit["findings"][0]["message"]
    assert "sentiment" in audit["findings"][0]["message"]
