import pytest

from quant_ai.evidence_extractor import CompactEvidenceBundle, CompactFact
from quant_ai.grounded_workflow import (
    ActionProbabilities,
    AgentReport,
    CitedClaim,
    ModalityContribution,
    TradeDecision,
    TradeProposal,
    evidence_freshness,
    gemini_json_schema,
    market_trend_anchor,
    run_tradingagents_style,
    validate_citations,
    validate_protocol_v3,
)


def compact_bundle():
    return CompactEvidenceBundle(
        ticker="AAPL",
        decision_time="2025-01-10T16:00:00-05:00",
        generated_at="2026-09-16T00:00:00Z",
        source_bundle_sha256="hash",
        facts=[
            CompactFact(
                fact_id="market.close.latest",
                modality="market",
                statement="Close was $100.",
                as_of="2025-01-10",
                source_evidence_ids=["raw.close"],
                value=100,
                unit="USD",
            ),
            CompactFact(
                fact_id="fundamentals.services",
                modality="fundamentals",
                statement="Services grew.",
                as_of="2024-11-01",
                source_evidence_ids=["sec.10k"],
            ),
            CompactFact(
                fact_id="macro.rates",
                modality="macro",
                statement="Rates declined.",
                as_of="2025-01-09",
                source_evidence_ids=["fred.rate"],
            ),
        ],
    )


@pytest.mark.parametrize("protocol", [2, 5])
def test_workflow_preserves_roles_and_validates_every_stage(protocol) -> None:
    calls = []
    prompts = {}

    def fake_generate(role, prompt, schema):
        calls.append(role)
        prompts[role] = prompt
        if schema is TradeDecision:
            return TradeDecision(
                action="HOLD",
                confidence=0.6,
                horizon_trading_days=7,
                position_size_fraction=0.0,
                thesis="Mixed evidence.",
                claims=[
                    CitedClaim(
                        text="Services grew.",
                        direction="bullish",
                        evidence_fact_ids=["fundamentals.services"],
                    )
                ],
                invalidation=CitedClaim(
                    text="Reassess on price change.",
                    direction="neutral",
                    evidence_fact_ids=["market.close.latest"],
                ),
                missing_data=["social sentiment"],
                action_probabilities=ActionProbabilities(buy=0.2, hold=0.6, sell=0.2),
                modality_contributions=[
                    ModalityContribution(
                        modality=name, direction="neutral", weight=1.0 if name == "market" else 0,
                        rationale="Known price or abstention.",
                        evidence_fact_ids=["market.close.latest"] if name == "market" else [],
                    )
                    for name in (
                        "market", "fundamentals", "macro", "news", "regulatory", "sentiment",
                    )
                ],
            )
        if schema is TradeProposal:
            return TradeProposal(
                action="HOLD",
                thesis="Mixed evidence.",
                claims=[
                    CitedClaim(
                        text="Price is known.",
                        direction="neutral",
                        evidence_fact_ids=["market.close.latest"],
                    )
                ],
                missing_data=["social sentiment"],
            )
        return AgentReport(
            role=role,
            summary="Grounded report.",
            claims=[
                CitedClaim(
                    text="Known fact.",
                    direction="neutral",
                    evidence_fact_ids=["market.close.latest"],
                )
            ],
        )

    reports, decision = run_tradingagents_style(
        compact_bundle(), fake_generate, protocol_version=protocol,
    )
    if protocol == 5:
        assert "No opponent has spoken" in prompts["bull_researcher"]
        assert '"role":"bull_researcher"' in prompts["bear_researcher"]
        assert '"role":"market_analyst"' in prompts["trader"]
        assert '"role":"aggressive_risk"' in prompts["conservative_risk"]
        assert '"role":"conservative_risk"' in prompts["neutral_risk"]
    else:
        assert "Debate history" not in prompts["bear_researcher"]
        assert "Prior risk arguments" not in prompts["neutral_risk"]
    assert decision.action.value == "HOLD"
    assert reports["sentiment_analyst"].claims == []
    assert calls == [
        "market_analyst",
        "fundamentals_analyst",
        "news_macro_analyst",
        "bull_researcher",
        "bear_researcher",
        "research_manager",
        "trader",
        "aggressive_risk",
        "conservative_risk",
        "neutral_risk",
        "portfolio_manager",
    ]


def test_workflow_restores_all_checkpointed_stages_without_calls() -> None:
    stages = {}

    def generate(role, prompt, schema):
        if schema is TradeDecision:
            return TradeDecision(
                action="HOLD",
                confidence=0.6,
                horizon_trading_days=7,
                position_size_fraction=0.0,
                thesis="Mixed.",
                claims=[
                    CitedClaim(
                        text="Known",
                        direction="neutral",
                        evidence_fact_ids=["market.close.latest"],
                    )
                ],
                invalidation=CitedClaim(
                    text="Change",
                    direction="neutral",
                    evidence_fact_ids=["market.close.latest"],
                ),
            )
        if schema is TradeProposal:
            return TradeProposal(
                action="HOLD",
                thesis="Mixed.",
                claims=[
                    CitedClaim(
                        text="Known",
                        direction="neutral",
                        evidence_fact_ids=["market.close.latest"],
                    )
                ],
            )
        return AgentReport(
            role=role,
            summary="Known.",
            claims=[
                CitedClaim(
                    text="Known",
                    direction="neutral",
                    evidence_fact_ids=["market.close.latest"],
                )
            ],
        )

    run_tradingagents_style(
        compact_bundle(),
        generate,
        checkpoint=lambda role, result: stages.__setitem__(role, result.model_dump(mode="json")),
    )

    def should_not_run(role, prompt, schema):
        raise AssertionError(f"unexpected model call for {role}")

    reports, decision = run_tradingagents_style(
        compact_bundle(), should_not_run, existing_stages=stages
    )
    assert decision.horizon_trading_days == 7
    assert reports["research_manager"].summary == "Known."


def test_unknown_citation_is_rejected() -> None:
    report = AgentReport(
        role="analyst",
        summary="bad",
        claims=[
            CitedClaim(
                text="Invented",
                direction="bullish",
                evidence_fact_ids=["missing.fact"],
            )
        ],
    )
    with pytest.raises(ValueError, match="unknown compact fact"):
        validate_citations(report, {"known.fact"})


def test_directional_action_requires_positive_position_size() -> None:
    with pytest.raises(ValueError, match="positive position_size_fraction"):
        TradeDecision(
            action="SELL",
            confidence=0.75,
            horizon_trading_days=7,
            position_size_fraction=0.0,
            thesis="Bearish.",
            claims=[
                CitedClaim(
                    text="Price fell.",
                    direction="bearish",
                    evidence_fact_ids=["market.close.latest"],
                )
            ],
            invalidation=CitedClaim(
                text="Price recovers.",
                direction="bullish",
                evidence_fact_ids=["market.close.latest"],
            ),
        )


def test_gemini_schema_removes_incompatible_additional_properties() -> None:
    schema = gemini_json_schema(AgentReport)

    def walk(value):
        if isinstance(value, dict):
            assert "additionalProperties" not in value
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(schema)
    assert schema["properties"]["claims"]["items"]["$ref"]


def test_protocol_v3_probabilities_and_selected_action_are_consistent() -> None:
    decision = TradeDecision(
        action="BUY",
        confidence=0.6,
        horizon_trading_days=7,
        position_size_fraction=0.5,
        thesis="Trend is positive.",
        claims=[
            CitedClaim(
                text="Price rose.",
                direction="bullish",
                evidence_fact_ids=["market.close.latest"],
            )
        ],
        invalidation=CitedClaim(
            text="Trend reverses.",
            direction="bearish",
            evidence_fact_ids=["market.close.latest"],
        ),
        action_probabilities=ActionProbabilities(buy=0.6, hold=0.3, sell=0.1),
        modality_contributions=[
            ModalityContribution(
                modality=modality,
                direction="bullish" if modality == "market" else "neutral",
                weight=1.0 if modality == "market" else 0.0,
                rationale="Positive trend." if modality == "market" else "No contribution.",
                evidence_fact_ids=["market.close.latest"] if modality == "market" else [],
            )
            for modality in (
                "market",
                "fundamentals",
                "macro",
                "news",
                "regulatory",
                "sentiment",
            )
        ],
    )
    validate_protocol_v3(decision)
    wrong = decision.model_copy(update={"action": "HOLD", "position_size_fraction": 0.0})
    with pytest.raises(ValueError, match="highest-probability"):
        validate_protocol_v3(wrong)


def test_trend_anchor_treats_overbought_rsi_as_context_not_reversal() -> None:
    bundle = compact_bundle().model_copy(
        update={
            "facts": compact_bundle().facts
            + [
                CompactFact(
                    fact_id="market.return_5d",
                    modality="market",
                    statement="Adjusted close rose 4%.",
                    as_of="2025-01-10",
                    source_evidence_ids=["raw.return"],
                    value=4.0,
                    unit="percent",
                ),
                CompactFact(
                    fact_id="market.rsi.latest",
                    modality="market",
                    statement="RSI was 75.",
                    as_of="2025-01-10",
                    source_evidence_ids=["raw.rsi"],
                    value=75.0,
                    unit="index",
                ),
            ]
        }
    )
    anchor = market_trend_anchor(bundle)
    assert anchor.action.value == "BUY"
    assert anchor.components["market.rsi.latest"] > 0
    assert evidence_freshness(bundle)["fundamentals"]["maximum_age_days"] == 70
