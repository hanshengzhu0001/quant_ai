import argparse
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from quant_ai import baseline
from quant_ai.baseline import UPSTREAM_REVISION, validate_inputs


def test_validate_inputs_normalizes_ticker() -> None:
    ticker, decision_date = validate_inputs(" aapl ", "2025-01-10")
    assert ticker == "AAPL"
    assert decision_date.isoformat() == "2025-01-10"


@pytest.mark.parametrize("ticker", ["../secret", "AAPL/../../x", "", "AAPL;rm"])
def test_validate_inputs_rejects_unsafe_ticker(ticker: str) -> None:
    with pytest.raises(ValueError):
        validate_inputs(ticker, "2025-01-10")


def test_validate_inputs_rejects_future_date() -> None:
    with pytest.raises(ValueError, match="future"):
        validate_inputs("AAPL", "2999-01-01")


def test_baseline_writes_complete_artifact_without_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    (root / "vendor" / "TradingAgents").mkdir(parents=True)
    config_path = root / "config.yaml"
    config_path.write_text(
        """
experiment_name: functional_test
analysts: [market]
llm:
  provider: google
  deep_model: fake-model
  quick_model: fake-model
workflow:
  max_debate_rounds: 1
  max_risk_rounds: 1
data:
  historical_mode: strict
""".strip(),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        baseline,
        "base_manifest",
        lambda **_: {
            "schema_version": 1,
            "created_at": "2025-02-01T00:00:00+00:00",
            "project_revision": "test-revision",
            "tradingagents_revision": UPSTREAM_REVISION,
            "config_path": str(config_path),
            "config_sha256": "test-hash",
            "runtime": {},
        },
    )

    default_config = ModuleType("tradingagents.default_config")
    default_config.DEFAULT_CONFIG = {}
    trading_graph = ModuleType("tradingagents.graph.trading_graph")

    class FakeGraph:
        def __init__(self, **kwargs):
            assert kwargs["selected_analysts"] == ["market"]

        def propagate(self, ticker, decision_date):
            assert (ticker, decision_date) == ("AAPL", "2025-01-10")
            return (
                {
                    "market_report": "| **Close Price** | $235.14 | test |",
                    "final_trade_decision": "Hold",
                },
                "Hold",
            )

    trading_graph.TradingAgentsGraph = FakeGraph
    monkeypatch.setitem(sys.modules, "tradingagents.default_config", default_config)
    monkeypatch.setitem(sys.modules, "tradingagents.graph.trading_graph", trading_graph)

    run_dir = baseline.run(
        argparse.Namespace(
            root=str(root),
            config=str(config_path),
            ticker="AAPL",
            date="2025-01-10",
            storage=str(tmp_path / "storage"),
            debug=False,
        )
    )

    manifest = json.loads((run_dir / "manifest.json").read_text())
    audit = json.loads((run_dir / "audit.json").read_text())
    grounding = json.loads((run_dir / "grounding.json").read_text())
    assert manifest["status"] == "succeeded"
    assert manifest["decision"] == "Hold"
    assert audit["run_id"] == manifest["run_id"]
    assert grounding["ledger"][0]["metric"] == "close"
    assert grounding["eligible_for_historical_evaluation"] is False
