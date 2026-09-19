from quant_ai.batch_report import _anchor_comparison


def test_anchor_comparison_measures_incremental_llm_value() -> None:
    rows = [
        {
            "decision_date": "2025-01-01",
            "predicted_action": "BUY",
            "anchor_action": "BUY",
            "realized_label_7d": "SELL",
            "asset_return_7d": -0.03,
            "benchmark_return_7d": 0.0,
        },
        {
            "decision_date": "2025-01-08",
            "predicted_action": "HOLD",
            "anchor_action": "SELL",
            "realized_label_7d": "HOLD",
            "asset_return_7d": 0.0,
            "benchmark_return_7d": 0.0,
        },
        {
            "decision_date": "2025-01-15",
            "predicted_action": "BUY",
            "anchor_action": "SELL",
            "realized_label_7d": "SELL",
            "asset_return_7d": -0.03,
            "benchmark_return_7d": 0.0,
        },
    ]

    comparison = _anchor_comparison(rows)

    assert comparison["action_agreement_rate"] == 0.33333333
    assert comparison["anchor_classification"]["accuracy"] == 0.33333333
    assert comparison["llm_correct_anchor_wrong"] == 1
    assert comparison["anchor_correct_llm_wrong"] == 1
    assert [row["decision_date"] for row in comparison["disagreements"]] == [
        "2025-01-08",
        "2025-01-15",
    ]


def test_anchor_comparison_handles_empty_rows() -> None:
    comparison = _anchor_comparison([])

    assert comparison["action_agreement_rate"] is None
    assert comparison["anchor_classification"] is None
    assert comparison["disagreements"] == []
