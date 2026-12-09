import numpy as np
import pandas as pd

from quant_ai import call_paper_q3 as q


def synthetic(n_days=40, names=6):
    days = pd.bdate_range("2026-10-01", periods=n_days)
    longs = [f"L{i}" for i in range(names)]
    shorts = [f"S{i}" for i in range(names)]
    daily = pd.DataFrame(0.0, index=days, columns=longs + shorts + ["SPY"])
    daily[longs] = 0.01
    events = pd.DataFrame(
        dict(
            keydevid=range(2 * names),
            symbol=longs + shorts,
            d0=days[2],
            side=[1] * names + [-1] * names,
        )
    )
    return events, daily


def test_sides_use_frozen_thresholds():
    assert list(q.sides(np.array([40, 53, 54, 56, 57, 70]))) == [-1, -1, 0, 0, 1, 1]


def test_book_holds_twenty_sessions_after_lag_and_charges_costs():
    events, daily = synthetic()
    b = q.book(events, daily, cost_bp=10)
    live = b[b.live]
    assert len(live) == q.HOLD
    # Entered at the close of d0 + LAG; first return is earned the session after.
    assert live.index[0] == daily.index[2 + q.LAG + 1]
    assert np.allclose(live.gross, 0.01)
    # Opening both legs is 2.0 turnover; drift then rebalances nothing (equal returns).
    assert np.isclose(live.turnover.iloc[0], 2.0)
    assert np.allclose(live.turnover.iloc[1:], 0.0)
    assert np.isclose(live.cost.iloc[0], 2.0 * 10 / 1e4 + q.BORROW)
    # Closing is charged on the first day after the window ends.
    after = b.loc[b.index > live.index[-1]]
    assert not after.live.iloc[0] and np.isclose(after.turnover.iloc[0], 2.0)


def test_book_stays_flat_below_minimum_names():
    events, daily = synthetic(names=q.MIN_NAMES - 1)
    assert not q.book(events, daily).live.any()


def test_complete_through_drops_unfinished_windows():
    events, daily = synthetic()
    late = events.assign(d0=daily.index[-5])
    both = pd.concat([events, late.assign(keydevid=late.keydevid + 100)])
    kept = q.complete_through(both, daily.index[-1])
    assert set(kept.d0) == {daily.index[2]}
