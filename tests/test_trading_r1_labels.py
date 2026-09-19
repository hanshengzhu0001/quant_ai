import numpy as np
import pandas as pd
import pytest

from quant_ai.trading_r1_labels import build_labels


def prices():
    rng = np.random.default_rng(41)
    return pd.DataFrame(
        {
            "ticker": "AAPL",
            "date": pd.bdate_range("2020-01-01", periods=260),
            "close": 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, 260))),
        }
    )


def test_future_prices_cannot_change_thresholds_or_training_targets():
    frame = prices()
    boundary = frame.date.iloc[170].strftime("%Y-%m-%d")
    before = build_labels(frame, train_end=boundary)
    frame.loc[171:, "close"] *= np.linspace(1.2, 3, len(frame) - 171)
    after = build_labels(frame, train_end=boundary)
    assert before["thresholds_by_ticker"] == after["thresholds_by_ticker"]
    assert [r for r in before["records"] if r["split"] == "train"] == [
        r for r in after["records"] if r["split"] == "train"
    ]
    assert all(r["label_end_date"] <= boundary for r in before["records"] if r["split"] == "train")
    assert all(r["label"] is None for r in before["records"][-15:])
    assert all(r["label"] is None for r in before["records"] if r["split"] == "purged")


def test_forward_direction_and_past_volatility():
    frame = prices()
    boundary = frame.date.iloc[170].strftime("%Y-%m-%d")
    frame.loc[220:, "close"] = frame.close.iloc[219] * np.exp(np.arange(1, 41) * 0.08)
    report = build_labels(frame, train_end=boundary)
    assert report["records"][219]["weighted_signal"] > 0
    assert report["records"][219]["label"] == "STRONG_BUY"


def test_each_ticker_has_independent_quantiles():
    frame = prices()
    other = frame.assign(ticker="MSFT", close=10000 / frame.close)
    combined = build_labels(pd.concat([frame, other]), train_end="2020-09-01")
    separate = build_labels(other, train_end="2020-09-01")
    assert combined["thresholds_by_ticker"]["MSFT"] == separate["thresholds_by_ticker"]["MSFT"]


def test_bad_prices_and_insufficient_history_fail():
    frame = prices()
    with pytest.raises(ValueError, match="mature training"):
        build_labels(frame, train_end="2020-01-10")
    with pytest.raises(ValueError, match="Duplicate"):
        build_labels(pd.concat([frame, frame]), train_end="2020-09-01")
    frame.loc[10, "close"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_labels(frame, train_end="2020-09-01")
