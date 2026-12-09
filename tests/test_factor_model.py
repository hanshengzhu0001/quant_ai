import numpy as np
import pandas as pd

from quant_ai import factor_model as fm


def panel(months=3, n=200, seed=0):
    idx = pd.date_range("2020-01-31", periods=months, freq="ME")
    cols = list(range(n))
    rng = np.random.default_rng(seed)
    score = pd.DataFrame(rng.normal(size=(months, n)), index=idx, columns=cols)
    ones = pd.DataFrame(1.0, index=idx, columns=cols)
    members = ones.astype(bool)
    return idx, cols, score, ones, members


def test_banding_holds_names_inside_exit_band_and_charges_entry_costs():
    idx, cols, score, ones, members = panel()
    zero = ones * 0.0
    # Month 2: the top name slips from top 10% to top 15%; it must be kept.
    top = score.iloc[0].idxmax()
    score.iloc[1] = score.iloc[0]
    score.iloc[1, top] = score.iloc[0].quantile(0.86)
    book = fm.banded_book(
        score, members, zero, ones, pd.Series(0.5, index=idx), ones, pd.Series(0.0, index=idx)
    )
    assert np.isclose(book.turnover.iloc[0], 2.0)
    assert np.isclose(book.cost.iloc[0], 2.0 * fm.COST_BP_LARGE / 1e4)
    # Kept inside the exit band, while a new name enters the top 10%.
    assert book.n_long.iloc[1] == book.n_long.iloc[0] + 1


def test_beta_hedge_removes_market_from_hedged_return():
    idx, cols, score, ones, members = panel(months=2)
    mkt = pd.Series(0.05, index=idx)
    ret_next = ones * 0.05
    beta = ones.copy()
    beta.loc[:, score.iloc[0].rank(pct=True) >= 0.9] = 1.5  # long leg beta 1.5
    ret_next.loc[:, beta.iloc[0] == 1.5] = 0.075
    book = fm.banded_book(score, members, ret_next, ones, pd.Series(0.5, index=idx), beta, mkt)
    assert np.isclose(book.gross.iloc[0], 0.025)
    assert np.isclose(book.hedged.iloc[0], 0.0)
