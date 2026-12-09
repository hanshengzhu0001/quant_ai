import numpy as np

from quant_ai import call_overlay as co
from tests.test_call_paper_q3 import synthetic


def test_event_book_hedges_beta_and_respects_lag_and_tiered_costs():
    events, daily = synthetic()
    daily["SPY"] = 0.01
    events = events.assign(beta=np.where(events.side == 1, 1.0, 0.0), bp=5.0, lag=0)
    b = co.event_book(events, daily, slots=100)
    held = b[b.names > 0]
    assert held.index[0] == daily.index[3]  # entered at the d0 close (lag 0)
    assert len(held) == co.HOLD
    # Longs earn 1%, market 1%, long beta 1, short beta 0: hedged return is ~0 on day one.
    assert np.isclose(held.hedged.iloc[0], 0.0)
    entry_cost = 12 * 5 / 1e4 / 100
    assert np.isclose(b.loc[daily.index[3], "cost"], entry_cost + 0.06 * co.BORROW)
