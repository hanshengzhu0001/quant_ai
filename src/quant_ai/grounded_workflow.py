"""Citation-constrained TradingAgents-style multi-agent workflow for Gemini."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from quant_ai.evidence_extractor import CompactEvidenceBundle
from quant_ai.evidence_quality import audit_evidence_coverage
from quant_ai.provenance import write_json_atomic


class Direction(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class CitedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    direction: Direction
    evidence_fact_ids: list[str] = Field(min_length=1)


class AgentReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    summary: str
    claims: list[CitedClaim]
    missing_data: list[str] = Field(default_factory=list)


class TradeAction(str, Enum):
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"


class TradeDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: TradeAction
    confidence: float = Field(ge=0, le=1)
    horizon_trading_days: int = Field(ge=7, le=7)
    position_size_fraction: float = Field(ge=0, le=1)
    thesis: str
    claims: list[CitedClaim] = Field(min_length=1)
    invalidation: CitedClaim
    missing_data: list[str] = Field(default_factory=list)


class TradeProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: TradeAction
    thesis: str
    claims: list[CitedClaim] = Field(min_length=1)
    missing_data: list[str] = Field(default_factory=list)


Generator = Callable[[str, str, type[BaseModel]], BaseModel]


def gemini_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Return Gemini-compatible JSON Schema while retaining local strict validation.

    Gemini's ``response_schema`` transport rejects Pydantic's
    ``additionalProperties`` marker on some model/API combinations. The newer
    ``response_json_schema`` path accepts standard JSON Schema, but the marker
    is unnecessary because we validate the returned JSON with the original
    strict Pydantic model.
    """

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: clean(item) for key, item in value.items() if key != "additionalProperties"
            }
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return clean(schema.model_json_schema())


def validate_citations(output: BaseModel, known_fact_ids: set[str]) -> None:
    claims = list(getattr(output, "claims", []))
    invalidation = getattr(output, "invalidation", None)
    if invalidation is not None:
        claims.append(invalidation)
    unknown = sorted(
        {
            citation
            for claim in claims
            for citation in claim.evidence_fact_ids
            if citation not in known_fact_ids
        }
    )
    if unknown:
        raise ValueError(f"model cited unknown compact fact IDs: {unknown}")


def _facts_for(bundle: CompactEvidenceBundle, modalities: set[str]) -> str:
    selected = [
        fact.model_dump(mode="json") for fact in bundle.facts if fact.modality in modalities
    ]
    return json.dumps(selected, ensure_ascii=False, separators=(",", ":"))


def _reports_payload(reports: list[AgentReport]) -> str:
    return json.dumps(
        [report.model_dump(mode="json") for report in reports],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def run_tradingagents_style(
    bundle: CompactEvidenceBundle,
    generate: Generator,
    *,
    checkpoint: Callable[[str, BaseModel], None] | None = None,
) -> tuple[dict[str, BaseModel], TradeDecision]:
    """Run the paper's role sequence while enforcing compact-fact citations."""
    known = {fact.fact_id for fact in bundle.facts}
    reports: dict[str, Any] = {}

    analyst_specs = {
        "market_analyst": {"market"},
        "fundamentals_analyst": {"fundamentals"},
        "news_macro_analyst": {"news", "macro", "regulatory"},
    }
    for role, modalities in analyst_specs.items():
        prompt = (
            f"Decision time: {bundle.decision_time.isoformat()}. Ticker: {bundle.ticker}. "
            f"Act as the TradingAgents {role}. Analyze only the supplied facts. "
            "Every claim must cite one or more exact fact_id values. Do not use model memory, "
            "invent absent facts, or treat missing evidence as neutral evidence. Facts: "
            + _facts_for(bundle, modalities)
        )
        report = generate(role, prompt, AgentReport)
        validate_citations(report, known)
        reports[role] = report
        if checkpoint:
            checkpoint(role, report)

    reports["sentiment_analyst"] = AgentReport(
        role="sentiment_analyst",
        summary="No point-in-time social sentiment evidence was supplied; abstaining.",
        claims=[],
        missing_data=["Point-in-time social-media sentiment"],
    )
    if checkpoint:
        checkpoint("sentiment_analyst", reports["sentiment_analyst"])

    analyst_payload = _reports_payload(list(reports.values()))
    for stance in ("bull_researcher", "bear_researcher"):
        report = generate(
            stance,
            f"Act as the TradingAgents {stance}. Challenge the opposing case and construct the "
            "strongest evidence-grounded argument from these analyst reports. Preserve exact "
            f"fact_id citations; add no outside facts. Reports: {analyst_payload}",
            AgentReport,
        )
        validate_citations(report, known)
        reports[stance] = report
        if checkpoint:
            checkpoint(stance, report)

    debate_payload = _reports_payload([reports["bull_researcher"], reports["bear_researcher"]])
    research_manager = generate(
        "research_manager",
        "Act as the TradingAgents research manager. Resolve the Bull/Bear debate without adding "
        f"facts. Preserve citations and state unresolved conflicts. Debate: {debate_payload}",
        AgentReport,
    )
    validate_citations(research_manager, known)
    reports["research_manager"] = research_manager
    if checkpoint:
        checkpoint("research_manager", research_manager)

    trader = generate(
        "trader",
        "Act as the TradingAgents trader. Propose a BUY, HOLD, or SELL plan for a 7-trading-day "
        "research horizon. Use only cited evidence and explicitly acknowledge missing sentiment. "
        f"Research manager: {research_manager.model_dump_json()}",
        TradeProposal,
    )
    validate_citations(trader, known)
    reports["trader"] = trader
    if checkpoint:
        checkpoint("trader", trader)

    risk_reports: list[AgentReport] = []
    for role in ("aggressive_risk", "conservative_risk", "neutral_risk"):
        risk = generate(
            role,
            f"Act as the TradingAgents {role} analyst. Stress-test the trader plan, using only "
            f"existing fact_id citations. Trader: {trader.model_dump_json()}",
            AgentReport,
        )
        validate_citations(risk, known)
        reports[role] = risk
        risk_reports.append(risk)
        if checkpoint:
            checkpoint(role, risk)

    all_modalities = {"market", "fundamentals", "macro", "news", "regulatory"}
    final_prompt = (
        "Act as the TradingAgents portfolio manager. Make the final BUY/HOLD/SELL decision. "
        "Use the supplied trader and three risk reports, keep the fixed 7-trading-day horizon, "
        "select a 0-1 position fraction, and cite only exact fact_id values. An unsupported "
        "claim is not "
        "allowed. Missing DOJ and sentiment evidence must not be filled from memory. Trader: "
        f"{trader.model_dump_json()} Risk reports: {_reports_payload(risk_reports)} "
        f"Available compact facts: {_facts_for(bundle, all_modalities)}"
    )
    decision = generate("portfolio_manager", final_prompt, TradeDecision)
    validate_citations(decision, known)
    if checkpoint:
        checkpoint("portfolio_manager", decision)
    return reports, decision


def gemini_generator(api_key: str, model: str) -> Generator:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def generate(role: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    f"You are {role} inside an auditable financial research simulation. "
                    "This is research, not an instruction to execute a live trade."
                ),
                response_mime_type="application/json",
                response_json_schema=gemini_json_schema(schema),
                temperature=0,
            ),
        )
        return schema.model_validate_json(response.text)

    return generate


def run_file(compact_path: Path, *, model: str, api_key: str) -> Path:
    payload = compact_path.read_bytes()
    bundle = CompactEvidenceBundle.model_validate_json(payload)
    coverage = audit_evidence_coverage(bundle)
    write_json_atomic(compact_path.with_name("evidence_coverage.json"), coverage)
    if not coverage["eligible_for_paid_prediction"]:
        raise ValueError(
            "evidence coverage gate rejected paid prediction: "
            + "; ".join(coverage["blockers"])
        )
    output = compact_path.with_name("grounded_workflow.json")
    artifact: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "compact_sha256": hashlib.sha256(payload).hexdigest(),
        "stages": {},
    }

    def checkpoint(stage: str, result: BaseModel) -> None:
        artifact["stages"][stage] = result.model_dump(mode="json")
        write_json_atomic(output, artifact)

    try:
        _, decision = run_tradingagents_style(
            bundle, gemini_generator(api_key, model), checkpoint=checkpoint
        )
        artifact["status"] = "succeeded"
        artifact["decision"] = decision.model_dump(mode="json")
    except Exception as exc:
        artifact["status"] = "failed"
        artifact["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json_atomic(output, artifact)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grounded TradingAgents-style Gemini workflow")
    parser.add_argument("compact", type=Path)
    parser.add_argument("--model", default="gemini-3.1-pro-preview")
    args = parser.parse_args()
    api_key = os.getenv("GOOGLE_API_KEY", "")
    if not api_key:
        raise SystemExit("GOOGLE_API_KEY is required")
    output = run_file(args.compact, model=args.model, api_key=api_key)
    print(f"Grounded workflow artifact: {output}")


if __name__ == "__main__":
    main()
