from quant_ai.sft_baselines import evaluate_simple_baselines


def _row(sample: int, split: str, action: str, value: float):
    return {
        "sample_id": f"AAPL.2024-01-{sample:02d}",
        "split": split,
        "input": {
            "ticker": "AAPL",
            "decision_time": f"2024-01-{sample:02d}T16:00:00-05:00",
            "facts": [
                {
                    "fact_id": "market.signal",
                    "as_of": f"2024-01-{sample:02d}",
                    "value": value,
                }
            ],
        },
        "target": {"action": action},
    }


def test_simple_baselines_are_train_only_and_complete():
    train = [
        _row(2, "train", "SELL", -2),
        _row(3, "train", "SELL", -1),
        _row(4, "train", "BUY", 1),
        _row(5, "train", "BUY", 2),
    ]
    validation = [
        _row(6, "validation", "SELL", -1.5),
        _row(7, "validation", "BUY", 1.5),
    ]
    result = evaluate_simple_baselines(train, validation)
    assert result["train_distribution"]["SELL"] == 2
    assert result["train_distribution"]["BUY"] == 2
    assert result["numeric_logistic_balanced"]["count"] == 2
    assert set(result["numeric_logistic_balanced"]["confusion_matrix"]) == {
        "STRONG_SELL",
        "SELL",
        "HOLD",
        "BUY",
        "STRONG_BUY",
    }
