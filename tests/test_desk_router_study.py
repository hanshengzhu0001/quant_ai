import pandas as pd

from quant_ai.desk_router_study import training_rows


def test_counterfactual_uses_following_opens_and_requires_maturity():
    dates = ["2023-12-15", "2023-12-18", "2023-12-22", "2023-12-26", "2023-12-29", "2024-01-02"]
    prices = pd.DataFrame({"Date": dates, "Open": [200, 100, 50, 110, 1000, 10]})
    targets = pd.DataFrame(
        {"trend": 0.5, "pullback": 0.0, "trend_net_63": 0.1, "pullback_net_63": 0.01},
        index=dates[::2],
    )
    train = training_rows(prices, targets)
    assert train.index.tolist() == ["2023-12-15"]
    assert train.trend_won.iloc[0]
    assert train.label_end.iloc[0] == "2023-12-26"
