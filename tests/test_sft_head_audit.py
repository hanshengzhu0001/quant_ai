import numpy as np
import pytest

from quant_ai.sft_dataset import DECISION_LABELS
from quant_ai.sft_head_audit import head_memorization, inspect_features, probe_controls


def records():
    return [
        {"sample_id": f"AAPL.{label}.{i}", "completion": [{"content": label}]}
        for label in DECISION_LABELS for i in range(5)
    ]


def test_rejects_nonfinite_or_misaligned_features():
    with pytest.raises(ValueError, match="shape"):
        inspect_features(np.ones((2, 5)), records())
    with pytest.raises(ValueError, match="non-finite"):
        inspect_features(np.full((25, 5), np.nan), records())


def test_conflicting_identical_representations_are_reported():
    report = inspect_features(np.ones((25, 5)), records())
    assert report["unique_vectors"] == 1
    assert len(report["conflicting_duplicate_vectors"][0]) == 25


def test_explicit_head_learns_separable_controls_and_updates_weights():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    x = np.repeat(np.eye(5, dtype=np.float32), 5, axis=0)
    report = head_memorization(x, records(), steps=2000)
    assert report["passed"]
    assert report["history"][0]["pre_clip_gradient_norm"] > 0
    assert report["history"][0]["weight_update_norm"] > 0


def test_probe_reports_both_objectives_and_preserves_class_order():
    pytest.importorskip("sklearn")
    x = np.repeat(np.eye(5, dtype=np.float32), 5, axis=0)
    report = probe_controls(x, records(), x, records())
    assert len(report["runs"]) == 8
    for run in report["runs"].values():
        assert run["train"]["accuracy"] == 1
        assert run["validation"]["accuracy"] == 1
        assert run["converged"]
