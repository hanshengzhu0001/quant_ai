"""Citation-constrained TradingAgents-style multi-agent workflow for Gemini."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_ai.evidence_extractor import CompactEvidenceBundle
from quant_ai.evidence_quality import audit_evidence_coverage
from quant_ai.provenance import write_json_atomic

WORKFLOW_PROTOCOL_VERSION = 2
LATEST_EXPERIMENTAL_PROTOCOL_VERSION = 4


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


class ActionProbabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    buy: float = Field(ge=0, le=1)
    hold: float = Field(ge=0, le=1)
    sell: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def probabilities_sum_to_one(self):
        if abs(self.buy + self.hold + self.sell - 1.0) > 1e-6:
            raise ValueError("BUY/HOLD/SELL probabilities must sum to 1")
        return self


class ModalityContribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modality: Literal[
        "market", "fundamentals", "macro", "news", "regulatory", "sentiment"
    ]
    direction: Direction
    weight: float = Field(ge=0, le=1)
    rationale: str
    evidence_fact_ids: list[str] = Field(default_factory=list)


class TrendAnchor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: TradeAction
    score: float = Field(ge=-1, le=1)
    components: dict[str, float]
    evidence_fact_ids: list[str]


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
    action_probabilities: ActionProbabilities | None = None
    modality_contributions: list[ModalityContribution] | None = None

    @model_validator(mode="after")
    def action_matches_position_size(self):
        if self.action == TradeAction.HOLD and self.position_size_fraction != 0:
            raise ValueError("HOLD requires position_size_fraction=0")
        if self.action in {TradeAction.BUY, TradeAction.SELL} and self.position_size_fraction <= 0:
            raise ValueError("BUY/SELL require a positive position_size_fraction")
        return self


def market_trend_anchor(bundle: CompactEvidenceBundle) -> TrendAnchor:
    """Create a causal, deterministic trend prior; the LLM may disagree explicitly."""
    facts = {fact.fact_id: fact for fact in bundle.facts}
    components: dict[str, float] = {}
    cited: list[str] = []

    def add(fact_id: str, value: float) -> None:
        components[fact_id] = max(-1.0, min(1.0, value))
        cited.append(fact_id)

    for horizon, scale in (("market.return_5d", 2.0), ("market.return_20d", 4.0)):
        fact = facts.get(horizon)
        if fact and fact.value is not None:
            add(horizon, fact.value / scale)

    close_fact = facts.get("market.ohlcv.latest")
    close_match = re.search(r"close \$([\d.]+)", close_fact.statement) if close_fact else None
    close = float(close_match.group(1)) if close_match else None
    if close is not None:
        for metric in ("close_10_ema", "close_50_sma", "close_200_sma", "vwma"):
            fact_id = f"market.{metric}.latest"
            fact = facts.get(fact_id)
            if fact and fact.value:
                add(fact_id, 1.0 if close > fact.value else -1.0)
        cited.append("market.ohlcv.latest")

    macdh = facts.get("market.macdh.latest")
    if macdh and macdh.value is not None:
        add(macdh.fact_id, 1.0 if macdh.value > 0 else -1.0 if macdh.value < 0 else 0.0)

    # RSI is contextual: overbought/oversold alone is not a reversal signal.
    rsi = facts.get("market.rsi.latest")
    directional = sum(components.values())
    if rsi and rsi.value is not None and (rsi.value >= 70 or rsi.value <= 30):
        add(rsi.fact_id, 0.25 if directional > 0 else -0.25 if directional < 0 else 0.0)

    score = sum(components.values()) / len(components) if components else 0.0
    action = (
        TradeAction.BUY
        if score >= 0.2
        else TradeAction.SELL
        if score <= -0.2
        else TradeAction.HOLD
    )
    return TrendAnchor(
        action=action,
        score=round(score, 6),
        components=components,
        evidence_fact_ids=list(dict.fromkeys(cited)),
    )


def evidence_freshness(bundle: CompactEvidenceBundle) -> dict[str, dict[str, float | int]]:
    """Summarize point-in-time age so slow evidence cannot masquerade as a fresh catalyst."""
    result: dict[str, dict[str, float | int]] = {}
    decision_date = bundle.decision_time.date()
    for modality in {fact.modality for fact in bundle.facts}:
        ages = [
            (decision_date - fact.as_of).days
            for fact in bundle.facts
            if fact.modality == modality
        ]
        result[modality] = {
            "minimum_age_days": min(ages),
            "median_age_days": sorted(ages)[len(ages) // 2],
            "maximum_age_days": max(ages),
        }
    return result


def validate_protocol_v3(
    decision: TradeDecision, *, require_all_modalities: bool = False
) -> None:
    if decision.action_probabilities is None or decision.modality_contributions is None:
        raise ValueError("protocol v3 requires probabilities and modality contributions")
    probabilities = {
        TradeAction.BUY: decision.action_probabilities.buy,
        TradeAction.HOLD: decision.action_probabilities.hold,
        TradeAction.SELL: decision.action_probabilities.sell,
    }
    if decision.action != max(probabilities, key=probabilities.get):
        raise ValueError("protocol v3 action must be the highest-probability class")
    if abs(decision.confidence - probabilities[decision.action]) > 1e-6:
        raise ValueError("protocol v3 confidence must equal selected-action probability")
    if not decision.modality_contributions:
        raise ValueError("protocol v3 requires at least one modality contribution")
    modalities = [item.modality for item in decision.modality_contributions]
    if len(modalities) != len(set(modalities)):
        raise ValueError("protocol v3 modality contributions must be unique")
    required_modalities = {
        "market",
        "fundamentals",
        "macro",
        "news",
        "regulatory",
        "sentiment",
    }
    if require_all_modalities and set(modalities) != required_modalities:
        missing = sorted(required_modalities - set(modalities))
        extra = sorted(set(modalities) - required_modalities)
        raise ValueError(
            f"protocol v3 requires all modality contributions; missing={missing}, extra={extra}"
        )
    total_weight = sum(item.weight for item in decision.modality_contributions)
    if abs(total_weight - 1.0) > 1e-6:
        raise ValueError("protocol v3 modality contribution weights must sum to 1")


class TradeProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: TradeAction
    thesis: str
    claims: list[CitedClaim] = Field(min_length=1)
    missing_data: list[str] = Field(default_factory=list)


Generator = Callable[[str, str, type[BaseModel]], BaseModel]
UsageCallback = Callable[[str, dict[str, int]], None]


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
    contributions = getattr(output, "modality_contributions", None) or []
    unknown = sorted(
        {
            citation
            for claim in claims
            for citation in claim.evidence_fact_ids
            if citation not in known_fact_ids
        }
        | {
            citation
            for contribution in contributions
            for citation in contribution.evidence_fact_ids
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
    existing_stages: dict[str, Any] | None = None,
    protocol_version: int = 2,
) -> tuple[dict[str, BaseModel], TradeDecision]:
    """Run a compact-evidence extension, not the upstream LangGraph implementation.

    Protocol 5 adds sequential debate context; prior protocols retain their prompts.
    """
    known = {fact.fact_id for fact in bundle.facts}
    reports: dict[str, Any] = {}
    existing_stages = existing_stages or {}

    def restore(stage: str, schema: type[BaseModel]) -> BaseModel | None:
        payload = existing_stages.get(stage)
        if payload is None:
            return None
        restored = schema.model_validate(payload)
        validate_citations(restored, known)
        return restored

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
        report = restore(role, AgentReport) or generate(role, prompt, AgentReport)
        validate_citations(report, known)
        reports[role] = report
        if checkpoint:
            checkpoint(role, report)

    reports["sentiment_analyst"] = restore("sentiment_analyst", AgentReport) or AgentReport(
        role="sentiment_analyst",
        summary="No point-in-time social sentiment evidence was supplied; abstaining.",
        claims=[],
        missing_data=["Point-in-time social-media sentiment"],
    )
    if checkpoint:
        checkpoint("sentiment_analyst", reports["sentiment_analyst"])

    analyst_payload = _reports_payload(list(reports.values()))
    for stance in ("bull_researcher", "bear_researcher"):
        debate_context = ""
        if protocol_version >= 5:
            prior = [reports[name] for name in ("bull_researcher",) if name in reports]
            debate_context = (
                " Debate history (only respond to arguments actually present): "
                + _reports_payload(prior)
                if prior else " You are opening the debate. No opponent has spoken; "
                "present your own case without inventing an opposing statement."
            )
        report = restore(stance, AgentReport) or generate(
            stance,
            f"Act as the TradingAgents {stance}. Challenge the opposing case and construct the "
            "strongest evidence-grounded argument from these analyst reports. Preserve exact "
            f"fact_id citations; add no outside facts. Reports: {analyst_payload}"
            + debate_context,
            AgentReport,
        )
        validate_citations(report, known)
        reports[stance] = report
        if checkpoint:
            checkpoint(stance, report)

    debate_payload = _reports_payload([reports["bull_researcher"], reports["bear_researcher"]])
    research_manager = restore("research_manager", AgentReport) or generate(
        "research_manager",
        "Act as the TradingAgents research manager. Resolve the Bull/Bear debate without adding "
        f"facts. Preserve citations and state unresolved conflicts. Debate: {debate_payload}",
        AgentReport,
    )
    validate_citations(research_manager, known)
    reports["research_manager"] = research_manager
    if checkpoint:
        checkpoint("research_manager", research_manager)

    trader = restore("trader", TradeProposal) or generate(
        "trader",
        "Act as the TradingAgents trader. Propose a BUY, HOLD, or SELL plan for a 7-trading-day "
        "research horizon. Use only cited evidence and explicitly acknowledge missing sentiment. "
        f"Research manager: {research_manager.model_dump_json()}"
        + (f" Analyst reports: {analyst_payload}" if protocol_version >= 5 else ""),
        TradeProposal,
    )
    validate_citations(trader, known)
    reports["trader"] = trader
    if checkpoint:
        checkpoint("trader", trader)

    risk_reports: list[AgentReport] = []
    for role in ("aggressive_risk", "conservative_risk", "neutral_risk"):
        risk = restore(role, AgentReport) or generate(
            role,
            f"Act as the TradingAgents {role} analyst. Stress-test the trader plan, using only "
            f"existing fact_id citations. Trader: {trader.model_dump_json()}"
            + (
                f" Analyst reports: {analyst_payload}. Prior risk arguments: "
                + _reports_payload(risk_reports)
                + ". Address actual prior arguments; if empty, open with your own case."
                if protocol_version >= 5 else ""
            ),
            AgentReport,
        )
        validate_citations(risk, known)
        reports[role] = risk
        risk_reports.append(risk)
        if checkpoint:
            checkpoint(role, risk)

    all_modalities = {"market", "fundamentals", "macro", "news", "regulatory"}
    protocol_guidance = ""
    if protocol_version >= 3:
        anchor = market_trend_anchor(bundle)
        contribution_guidance = (
            "Report exactly one contribution for each of market, fundamentals, macro, news, "
            "regulatory, and sentiment, including zero-weight abstentions when evidence is absent; "
            "all weights must sum to 1 and every positive weight must cite evidence. "
            if protocol_version >= 4
            else "Report each material modality's directional contribution and normalized weight. "
        )
        protocol_guidance = (
            " Protocol v3 requirements: return estimated BUY/HOLD/SELL probabilities that sum "
            "to 1; action must be their argmax and confidence must equal that probability. "
            + contribution_guidance
            + "Missing data "
            "increases "
            "uncertainty but is not evidence for HOLD. For this seven-session horizon, distinguish "
            "trend continuation from mean reversion: RSI above 70 or price above an upper "
            "Bollinger "
            "band is not bearish without cited reversal confirmation. Treat slow fundamentals and "
            "regulation as background unless a fresh dated catalyst connects them to the horizon. "
            f"Deterministic trend anchor: {anchor.model_dump_json()}. It is a transparent prior, "
            "not a forced answer; any disagreement must be explained with cited fresh evidence. "
            "Evidence "
            f"freshness in days: {json.dumps(evidence_freshness(bundle), separators=(',', ':'))}."
        )
    final_prompt = (
        "Act as the TradingAgents portfolio manager. Make the final BUY/HOLD/SELL decision. "
        "Use the supplied trader and three risk reports, keep the fixed 7-trading-day horizon, "
        "and cite only exact fact_id values. position_size_fraction is absolute new exposure: "
        "it must be 0 for HOLD and strictly positive for BUY/SELL. Do not call regulatory risk "
        "severe or claim financial/monetization impact unless a cited fact explicitly supports "
        "that wording. An unsupported claim is not "
        "allowed. Missing DOJ and sentiment evidence must not be filled from memory. Trader: "
        f"{trader.model_dump_json()} Risk reports: {_reports_payload(risk_reports)} "
        f"Available compact facts: {_facts_for(bundle, all_modalities)}"
        + protocol_guidance
    )
    decision = restore("portfolio_manager", TradeDecision) or generate(
        "portfolio_manager", final_prompt, TradeDecision
    )
    validate_citations(decision, known)
    if protocol_version >= 3:
        validate_protocol_v3(decision, require_all_modalities=protocol_version >= 4)
    if checkpoint:
        checkpoint("portfolio_manager", decision)
    return reports, decision


def gemini_generator(
    api_key: str,
    model: str,
    *,
    on_usage: UsageCallback | None = None,
    before_call: Callable[[str], None] | None = None,
) -> Generator:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def generate(role: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        if before_call:
            before_call(role)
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
        usage = response.usage_metadata
        if on_usage:
            on_usage(
                role,
                {
                    "input_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
                    "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
                    "thinking_tokens": int(getattr(usage, "thoughts_token_count", 0) or 0),
                    "cached_input_tokens": int(
                        getattr(usage, "cached_content_token_count", 0) or 0
                    ),
                    "total_tokens": int(getattr(usage, "total_token_count", 0) or 0),
                },
            )
        return schema.model_validate_json(response.text)

    return generate


def run_file(
    compact_path: Path,
    *,
    model: str,
    api_key: str,
    input_usd_per_million: float = 2.0,
    output_usd_per_million: float = 12.0,
    max_requests: int | None = None,
    max_estimated_cost_usd: float | None = None,
    protocol_version: int = WORKFLOW_PROTOCOL_VERSION,
) -> Path:
    payload = compact_path.read_bytes()
    bundle = CompactEvidenceBundle.model_validate_json(payload)
    coverage = audit_evidence_coverage(bundle)
    write_json_atomic(compact_path.with_name("evidence_coverage.json"), coverage)
    if not coverage["eligible_for_paid_prediction"]:
        raise ValueError(
            "evidence coverage gate rejected paid prediction: "
            + "; ".join(coverage["blockers"])
        )
    output = compact_path.with_name(f"grounded_workflow.v{protocol_version}.json")
    compact_sha256 = hashlib.sha256(payload).hexdigest()
    artifact: dict[str, Any] | None = None
    if output.exists():
        candidate = json.loads(output.read_text())
        if (
            candidate.get("model") == model
            and candidate.get("compact_sha256") == compact_sha256
            and candidate.get("protocol_version") == protocol_version
        ):
            if candidate.get("status") == "succeeded":
                return output
            artifact = candidate
    if artifact is None:
        artifact = {
            "schema_version": 2,
            "status": "running",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "protocol_version": protocol_version,
            "method_boundary": {
                "kind": "original_extension",
                "reference": "TradingAgents v0.3.1",
                "executes_upstream_graph": False,
                "sequential_debate_context": protocol_version >= 5,
                "debate_passes": 1,
                "sentiment": "explicit abstention; no historical social source",
                "training": "none; provider inference only",
            },
            "compact_sha256": compact_sha256,
            "stages": {},
            "usage": {"calls": [], "totals": {}},
            "attempts": 0,
        }
        if protocol_version >= 3:
            artifact["protocol_inputs"] = {
                "deterministic_trend_anchor": market_trend_anchor(bundle).model_dump(
                    mode="json"
                ),
                "evidence_freshness_days": evidence_freshness(bundle),
            }
    artifact["status"] = "running"
    artifact.pop("error", None)
    artifact["attempts"] = int(artifact.get("attempts", 0)) + 1
    artifact["pricing"] = {
        "input_usd_per_million_tokens": input_usd_per_million,
        "output_usd_per_million_tokens_including_thinking": output_usd_per_million,
        "estimate_only": True,
    }
    usage_state = artifact.setdefault("usage", {"calls": [], "totals": {}})
    request_attempts = artifact.setdefault("request_attempts", [])

    def update_totals() -> None:
        calls = usage_state["calls"]
        input_tokens = sum(call["input_tokens"] for call in calls)
        output_tokens = sum(
            call["output_tokens"] + call["thinking_tokens"] for call in calls
        )
        usage_state["totals"] = {
            "requests_attempted": len(request_attempts),
            "responses_metered": len(calls),
            "input_tokens": input_tokens,
            "output_tokens_including_thinking": output_tokens,
            "total_tokens": sum(call["total_tokens"] for call in calls),
            "estimated_cost_usd": round(
                input_tokens * input_usd_per_million / 1_000_000
                + output_tokens * output_usd_per_million / 1_000_000,
                6,
            ),
        }

    update_totals()

    def before_call(role: str) -> None:
        totals = usage_state["totals"]
        if max_requests is not None and totals["requests_attempted"] >= max_requests:
            raise RuntimeError(f"request budget exhausted before {role}: {max_requests}")
        if (
            max_estimated_cost_usd is not None
            and totals["estimated_cost_usd"] >= max_estimated_cost_usd
        ):
            raise RuntimeError(
                f"estimated cost budget exhausted before {role}: "
                f"${max_estimated_cost_usd:.2f}"
            )
        request_attempts.append(
            {"role": role, "started_at": datetime.now(timezone.utc).isoformat()}
        )
        update_totals()
        write_json_atomic(output, artifact)

    def on_usage(role: str, usage: dict[str, int]) -> None:
        usage_state["calls"].append(
            {"role": role, "recorded_at": datetime.now(timezone.utc).isoformat(), **usage}
        )
        update_totals()
        write_json_atomic(output, artifact)

    def checkpoint(stage: str, result: BaseModel) -> None:
        artifact["stages"][stage] = result.model_dump(mode="json")
        write_json_atomic(output, artifact)

    try:
        _, decision = run_tradingagents_style(
            bundle,
            gemini_generator(
                api_key, model, on_usage=on_usage, before_call=before_call
            ),
            checkpoint=checkpoint,
            existing_stages=artifact["stages"],
            protocol_version=protocol_version,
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
