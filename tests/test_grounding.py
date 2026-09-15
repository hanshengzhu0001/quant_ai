from datetime import date

from quant_ai.grounding import (
    GroundedClaim,
    GroundedDecision,
    LedgerEvidence,
    extract_market_ledger,
    ground_manifest,
    validate_decision,
)

REPORT = """
| **Close Price** | $235.14 | down |
| **10 EMA** | $243.16 | bearish |
| **50 SMA** | $236.95 | weak |
| **RSI** | 37.31 | falling |
| **MACD / Hist** | 0.38 / -2.37 | bearish |
| **Bollinger Lower** | $235.79 | breached |
| **VWMA** | $246.81 | above price |
The longer trend remains above its 200 SMA ($213.59).
"""


def manifest():
    return {
        "run_id": "run-1",
        "request": {"ticker": "AAPL", "decision_date": "2025-01-10"},
        "state": {"market_report": REPORT, "final_trade_decision": "Hold because reasons"},
    }


def test_extracts_stable_report_derived_ledger():
    ledger = extract_market_ledger(manifest())
    metrics = {item.metric: item.value for item in ledger}
    assert metrics == {
        "bollinger_lower": 235.79,
        "close": 235.14,
        "ema_10": 243.16,
        "macd": 0.38,
        "macd_histogram": -2.37,
        "rsi_14": 37.31,
        "sma_200": 213.59,
        "sma_50": 236.95,
        "vwma": 246.81,
    }
    assert all(item.source_kind == "derived_from_report" for item in ledger)
    assert all(item.as_of == date(2025, 1, 10) for item in ledger)


def test_legacy_decision_is_not_eligible():
    result = ground_manifest(manifest())
    assert result["eligible_for_historical_evaluation"] is False
    assert result["grounded_decision"] is None
    assert result["evidence_quality"] == "derived_only"
    assert result["findings"][0]["code"] == "LEGACY_DECISION_HAS_NO_CITATIONS"


def test_decision_rejects_unknown_citation():
    ledger = [
        LedgerEvidence(
            evidence_id="market.AAPL.2025-01-10.close",
            ticker="AAPL",
            modality="market",
            metric="close",
            value=235.14,
            unit="USD",
            as_of="2025-01-10",
            source_kind="raw",
            source_field="vendor.chart",
        )
    ]
    decision = GroundedDecision(
        action="Hold",
        horizon_trading_days=7,
        confidence=0.5,
        claims=[GroundedClaim(text="Momentum is weak.", evidence_ids=["missing.macd"])],
        invalidation=GroundedClaim(
            text="Reassess on a material close move.",
            evidence_ids=["market.AAPL.2025-01-10.close"],
        ),
    )
    assert validate_decision(decision, ledger)[0]["code"] == "UNKNOWN_EVIDENCE_ID"
