import numpy as np
import pandas as pd
import pytest

from quant_ai.crsp_study import leg_returns, newey_west_t, signals


def test_momentum_skips_current_month_and_reversal_uses_it():
    idx = pd.period_range("2000-01", periods=13, freq="M")
    ret = pd.DataFrame({1: [0.01] * 12 + [0.5]}, index=idx)
    s = signals(ret, ret.abs() + 1)
    # Month 13 momentum covers months 2..12 only (11 x 1%), excluding month 13's 50%.
    assert s["momentum_12_2"].iloc[-1, 0] == pytest.approx(1.01**11 - 1)
    assert s["reversal_1m"].iloc[-1, 0] == -0.5


def test_turnover_is_measured_against_drifted_weights():
    idx = pd.period_range("2000-01", periods=2, freq="M")
    weights = pd.DataFrame({1: [0.5, 0.5], 2: [0.5, 0.5]}, index=idx)
    nxt = pd.DataFrame({1: [1.0, 0.0], 2: [0.0, 0.0]}, index=idx)
    gross, turnover = leg_returns(weights, nxt)
    assert gross.iloc[0] == pytest.approx(0.5)
    # After +100% on name 1 the book is 2/3, 1/3; rebalancing to 1/2 trades 1/3.
    assert turnover.iloc[1] == pytest.approx(1 / 3)


def test_newey_west_matches_plain_t_without_lags():
    x = np.array([0.01, -0.02, 0.03, 0.0, 0.02])
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert newey_west_t(x, lags=0) == pytest.approx(plain)
