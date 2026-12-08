import numpy as np
import pandas as pd
import pytest

from quant_ai.model_desk import CAL, model_targets, persist, shadow_session
from quant_ai.portfolio import simulate


def test_allocations_use_only_completed_sessions():
    days = CAL.sessions_in_range("2023-01-03", "2024-08-01")
    price = 100 + np.arange(len(days)) / 20 + np.sin(np.arange(len(days)) / 4)
    data = pd.DataFrame(
        {
            "Date": days.strftime("%Y-%m-%d"),
            **dict.fromkeys(["Open", "High", "Low", "Close"], price),
        }
    )
    full = model_targets(data)
    partial = model_targets(data.iloc[:-25])
    assert len(partial) > 5
    pd.testing.assert_frame_equal(full.loc[partial.index], partial)
    assert full.adaptive.between(0, 0.5).all()
    assert ((full.trend + full.pullback) / 2 == full.equal).all()


def test_target_at_next_open_and_partial_sale():
    days = pd.date_range("2026-01-05", periods=4, freq="B").strftime("%Y-%m-%d")
    prices = pd.DataFrame({"Date": days, **dict.fromkeys(["Open", "High", "Low", "Close"], 100.0)})
    signals = [
        dict(action="TARGET", decision_date=d, target_fraction=w)
        for d, w in zip(days[:3], [0.5, 0.25, 0], strict=True)
    ]
    book = simulate(prices, signals, fee_bps=0)
    assert [r["shares"] for r in book["ledger"]] == [0, 50, 25, 0]
    assert [r["cash"] for r in book["ledger"]] == [10000, 5000, 7500, 10000]
    with pytest.raises(ValueError):
        simulate(prices, [{**signals[0], "target_fraction": 1.01}])


def test_weekly_clock_uses_early_close_and_next_open():
    assert shadow_session("2026-11-27", pd.Timestamp("2026-11-27T18:01Z")).startswith("2026-11-30")
    for date, now in [
        ("2026-11-27", "2026-11-27T17:55Z"),
        ("2026-11-27", "2026-11-30T14:30Z"),
        ("2026-11-25", "2026-11-25T22:00Z"),
    ]:
        with pytest.raises(ValueError):
            shadow_session(date, pd.Timestamp(now))


def test_receipt_replay_and_conflict(tmp_path):
    path = tmp_path / "r"
    persist(path, b"a")
    persist(path, b"a")
    with pytest.raises(ValueError):
        persist(path, b"b")
    assert path.read_bytes() == b"a"


@pytest.mark.parametrize("invalid", [False, True])
def test_glm_proposal_or_equal_fallback(tmp_path, invalid):
    import hashlib
    import json

    from quant_ai.desk_manager import Proposal, propose
    from quant_ai.model_desk import VERSION

    bars = tmp_path / "prices"
    bars.write_bytes(b"frozen snapshot")
    path = tmp_path / "shadow" / "2026-11-27.json"
    now = pd.Timestamp("2026-11-27T18:01Z")
    scores = dict(trend=0, pullback=0.5, trend_net_63=-0.02, pullback_net_63=0.01)
    receipt = dict(
        mode="shadow",
        version=VERSION,
        decision_session=path.stem,
        observed_at=now.isoformat(),
        next_open=shadow_session(path.stem, now),
        input=dict(path=str(bars), sha256=hashlib.sha256(bars.read_bytes()).hexdigest()),
        target_fractions_and_scores=scores,
    )
    persist(path, json.dumps(receipt).encode())

    def generate(prompt):
        assert "trend_net_63" in prompt
        return Proposal(
            trend_weight_pct=90 if invalid else 40,
            cited_metric="trend_net_63",
            rationale="Trend has lower recent net return",
        )

    report = propose(path, generate, clock=lambda: now)
    assert report["target_fraction"] == (0.25 if invalid else 0.3)
    assert report["status"] == ("error_fallback" if invalid else "proposed")
    assert propose(path, lambda _: pytest.fail("Repeated call"), clock=lambda: now) == report
