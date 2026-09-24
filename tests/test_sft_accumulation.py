import pytest


def test_explicit_ce_matches_full_window_gradients_and_updates():
    pytest.importorskip("torch")
    pytest.importorskip("transformers", exc_type=ImportError)
    pytest.importorskip("accelerate")
    from quant_ai.sft_accumulation import accumulation_audit

    result = accumulation_audit()
    fixed = [row for row in result["cases"] if row["mode"] == "explicit_ce"]
    assert {row["accumulation"] for row in fixed} == {1, 16}
    assert result["explicit_ce_passed"]
    for row in fixed:
        assert row["gradient_match"]
        assert row["first_gradient_norm_ratio"] == pytest.approx(1.0, abs=1e-5)
        assert row["max_parameter_difference"] < 1e-6
