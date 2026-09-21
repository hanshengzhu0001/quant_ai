import pytest

from quant_ai.sft_dataset import DECISION_LABELS
from quant_ai.sft_metrics import classification_metrics


def test_perfect_five_class_metrics():
    targets = list(DECISION_LABELS)
    rows = [
        {candidate: float(candidate == target) for candidate in DECISION_LABELS}
        for target in targets
    ]
    metrics = classification_metrics(targets, rows, bins=5)
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["multiclass_brier"] == 0.0
    assert metrics["log_loss"] == 0.0
    assert metrics["ece"] == 0.0


def test_metrics_reject_incomplete_probabilities():
    with pytest.raises(ValueError, match="incomplete"):
        classification_metrics(["BUY"], [{"BUY": 1.0}])


def test_metrics_include_absent_classes_in_macro_average():
    row = {label: 0.0 for label in DECISION_LABELS}
    row["BUY"] = 1.0
    metrics = classification_metrics(["BUY"], [row])
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == pytest.approx(0.2)
    assert metrics["macro_f1"] == pytest.approx(0.2)
