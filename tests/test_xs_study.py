import pandas as pd
import pytest

from quant_ai.xs_study import tercile_weights, weekly_frame


def test_terciles_rank_within_each_week_and_sum_to_one():
    score = pd.DataFrame({"A": [1, 30], "B": [2, 20], "C": [3, 10]}, index=["w1", "w2"])
    long, short = tercile_weights(score)
    assert long.loc["w1"].tolist() == [0, 0, 1] and long.loc["w2"].tolist() == [1, 0, 0]
    assert short.loc["w1"].tolist() == [1, 0, 0] and short.loc["w2"].tolist() == [0, 0, 1]
    assert long.sum(axis=1).tolist() == short.sum(axis=1).tolist() == [1, 1]


def test_week_return_runs_from_next_open_to_following_next_open():
    dates = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-12", "2024-01-16", "2024-01-19"])
    close = pd.DataFrame({"A": 1.0}, index=dates)
    open_ = pd.DataFrame({"A": [1, 100, 1, 110, 1.0]}, index=dates)
    weeks, forward = weekly_frame(close, open_)
    assert weeks.index[0] == dates[0]
    assert forward.loc[dates[0], "A"] == pytest.approx(0.1)
