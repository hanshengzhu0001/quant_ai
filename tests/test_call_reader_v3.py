import numpy as np

from quant_ai import call_reader_v3 as v3
from tests.test_call_paper_q3 import synthetic


def test_mid_rank_handles_ties():
    assert list(v3.mid_rank([1, 2, 2, 3], np.array([0, 2, 4]))) == [0.0, 0.5, 1.0]


def test_fixed_book_trades_each_name_twice_and_never_rebalances():
    events, daily = synthetic()
    b = v3.book_fixed(events, daily, slots=100, cost_bp=10)
    held = b[b.long_names > 0]
    assert len(held) == v3.HOLD
    # Enter 12 names at 1/100; exit longs at their drifted weight, shorts unchanged.
    assert np.isclose(b.turnover.sum(), 0.12 + 0.06 * 1.01**v3.HOLD + 0.06)
    assert np.isclose(held.gross.iloc[0], 6 / 100 * 0.01)
    # Only entry and exit days trade.
    assert (b.turnover > 0).sum() == 2


def test_sides_from_reference():
    ref = dict(short_max=1.5, long_min=2.5)
    assert list(v3.sides(np.array([1.0, 2.0, 3.0]), ref)) == [-1, 0, 1]
