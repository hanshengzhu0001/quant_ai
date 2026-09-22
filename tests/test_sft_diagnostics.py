import pytest

from quant_ai.sft_dataset import DECISION_LABELS
from quant_ai.sft_diagnostics import (
    balanced_subset,
    diagnostic_decision,
    market_features,
)


def _record(index: int, label: str) -> dict:
    return {
        "sample_id": f"AAPL.2024-01-{index:02d}",
        "completion": [{"role": "assistant", "content": label}],
    }


def test_balanced_subset_is_deterministic_and_covers_every_class():
    records = [
        _record(label_index * 10 + index, label)
        for label_index, label in enumerate(DECISION_LABELS, 1)
        for index in range(1, 7)
    ]
    selected = balanced_subset(records, per_class=3)
    assert selected == balanced_subset(records, per_class=3)
    assert len(selected) == 15
    assert {
        label: sum(row["completion"][0]["content"] == label for row in selected)
        for label in DECISION_LABELS
    } == {label: 3 for label in DECISION_LABELS}


def test_balanced_subset_rejects_invalid_or_unavailable_size():
    with pytest.raises(ValueError, match="positive"):
        balanced_subset([], per_class=0)
    with pytest.raises(ValueError, match="Not enough"):
        balanced_subset([_record(1, "BUY")], per_class=1)


def test_market_features_normalize_prices_and_returns():
    row = {
        "input": {
            "ticker": "AAPL",
            "decision_time": "2024-11-07T16:00:00-05:00",
            "facts": [
                {
                    "fact_id": "market.ohlcv.latest",
                    "modality": "market",
                    "statement": "Open $98, high $102, low $97, close $100, volume 1",
                    "value": 100,
                },
                {
                    "fact_id": "market.close_50_sma.latest",
                    "modality": "market",
                    "statement": "50-day SMA was $80",
                    "value": 80,
                },
                {
                    "fact_id": "market.return_5d",
                    "modality": "market",
                    "statement": "Return was 5%",
                    "value": 5,
                },
                {
                    "fact_id": "market.rsi.latest",
                    "modality": "market",
                    "statement": "RSI was 75",
                    "value": 75,
                },
            ],
        }
    }
    features = market_features(row)
    assert features["market.return_5d"] == pytest.approx(0.05)
    assert features["market.rsi.latest"] == pytest.approx(0.5)
    assert features["relative:market.close_50_sma.latest"] == pytest.approx(0.8)
    assert features["distance:market.close_50_sma.latest"] == pytest.approx(-0.2)
    assert features["ticker=AAPL"] == 1.0


def _metrics(*, macro_f1: float, balanced: float, log_loss: float) -> dict:
    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced,
        "log_loss": log_loss,
    }


def test_diagnostic_decision_prioritizes_failed_memorization():
    result = diagnostic_decision(
        mini_overfit_passed=False,
        train_metrics=_metrics(macro_f1=0.1, balanced=0.2, log_loss=1.6),
        validation_metrics=_metrics(macro_f1=0.1, balanced=0.2, log_loss=1.6),
        market_probe={"models": {"market": _metrics(macro_f1=0.1, balanced=0.2, log_loss=1.6)}},
        embedding_probe={
            "best_c": "0.1",
            "runs": {"0.1": _metrics(macro_f1=0.1, balanced=0.2, log_loss=1.6)},
        },
        baseline_macro_f1=0.1,
        prior_log_loss=1.5,
    )
    assert result["conclusion"] == "training_implementation_or_optimization_failure"
    assert "does not prove" in result["limits"]
