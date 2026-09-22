import numpy as np
import pytest

from quant_ai.sft_classifier import balanced_oversample, classifier_metrics, validation_gate
from quant_ai.sft_dataset import DECISION_LABELS


def _record(index: int, label: str):
    return {
        "sample_id": f"AAPL.{index}",
        "completion": [{"role": "assistant", "content": label}],
    }


def test_balanced_oversample_is_deterministic_and_equal():
    records = []
    for label_index, label in enumerate(DECISION_LABELS, 1):
        records.extend(_record(label_index * 10 + i, label) for i in range(label_index))
    first, first_manifest = balanced_oversample(records, seed=3407)
    second, second_manifest = balanced_oversample(records, seed=3407)
    assert [row["sample_id"] for row in first] == [row["sample_id"] for row in second]
    assert first_manifest == second_manifest
    assert first_manifest["balanced"] == {label: 5 for label in DECISION_LABELS}
    assert len(first) == 25


def test_classifier_metrics_and_gate_for_perfect_predictions():
    logits = np.eye(5) * 20
    metrics = classifier_metrics(logits, np.arange(5))
    gate = validation_gate(metrics, prior_log_loss=1.5, baseline_macro_f1=0.2)
    assert metrics["macro_f1"] == 1.0
    assert metrics["targets"] == list(DECISION_LABELS)
    assert gate["passed"] is True


def test_balance_rejects_absent_class():
    with pytest.raises(ValueError, match="missing classes"):
        balanced_oversample([_record(1, "BUY")], seed=3407)
