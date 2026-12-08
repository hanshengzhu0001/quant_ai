import pandas as pd
import pytest

from quant_ai.desk_attribution import attribute


def test_open_gap_costs_and_last_pending_week():
    days = ["2026-12-04", "2026-12-07", "2026-12-11", "2026-12-14", "2026-12-18"]
    prices = pd.DataFrame(
        dict(
            Date=days,
            Open=[90, 100, 100, 110, 110],
            High=[90, 100, 100, 110, 110],
            Low=[90, 100, 100, 110, 110],
            Close=[90, 100, 100, 110, 110],
        )
    )
    t = pd.DataFrame(
        dict(trend=[0.5, 0, 0], pullback=[0, 0, 0], equal=[0.25, 0, 0], constant_tilt=[0.3, 0, 0]),
        index=days[::2],
    )
    result = attribute(prices, t, ["equal", "constant_tilt"])
    first, sale, pending = result["weekly"][:3]
    assert first["net_pnl"] == pytest.approx(250 - first["fee"] - first["slippage"])
    assert sale["net_pnl"] == pytest.approx(-sale["fee"] - sale["slippage"])
    assert pending["entry"] is None and pending["net_pnl"] == 0
    assert result["methods"]["constant_tilt"]["versus"]["equal"]["changed_target_executed"] == 1


def test_dividend_belongs_to_prior_week_and_survives_sale():
    days = ["2026-09-11", "2026-09-14", "2026-09-17", "2026-09-18", "2026-10-30"]
    prices = pd.DataFrame(
        dict(
            Date=days,
            Open=[100, 100, 100, 98, 98],
            Dividends=[0, 0, 0, 2, 0],
            **{"Stock Splits": 0},
        )
    )
    for field in ["Close", "High", "Low"]:
        prices[field] = prices.Open
    targets = pd.DataFrame(
        dict(trend=[0.5, 0], pullback=[0, 0], equal=[0.25, 0], constant_tilt=[0.3, 0]),
        index=[days[0], days[2]],
    )
    schedule = [dict(ex_date=days[3], pay_date=days[4], amount=2)]
    report = attribute(prices, targets, ["equal", "constant_tilt"], dividends=schedule)
    a, b = report["weekly"][:2]
    assert a["net_pnl"] == pytest.approx(-a["fee"] - a["slippage"])
    assert b["net_pnl"] == pytest.approx(-b["fee"] - b["slippage"])
    m = report["methods"]["equal"]
    assert m["daily_ledger"][-2]["shares"] == 0
    assert m["daily_ledger"][-2]["receivable"] == 50
    assert m["daily_ledger"][-1]["receivable"] == 0
    assert m["dividend_cash_received"] == 50
    assert abs(m["cash_identity_error"]) < 1e-7


def test_clock_and_missing_week_with_thanksgiving():
    from quant_ai.desk_observations import latest_close, missing_weeks

    assert latest_close(pd.Timestamp("2026-11-27T17:55Z")) == "2026-11-25"
    assert latest_close(pd.Timestamp("2026-11-27T18:05Z")) == "2026-11-27"
    assert missing_weeks("2026-11-27", "2026-12-04", [], pd.Timestamp("2026-12-06T22:00Z")) == [
        "2026-11-27"
    ]


def test_revision_cannot_replace_posted_balances():
    from quant_ai.desk_attribution import verify_posted_ledgers

    prior = dict(
        as_of="2026-12-07",
        methods={"equal": {"daily_ledger": [{"cash": 7500}]}},
        decision_hashes={},
    )
    new = dict(
        methods={"equal": {"daily_ledger": [{"cash": 7500}, {"cash": 7499}]}}, decision_hashes={}
    )
    verify_posted_ledgers(new, prior)
    new["methods"]["equal"]["daily_ledger"][0]["cash"] = 7501
    with pytest.raises(ValueError, match="balances changed"):
        verify_posted_ledgers(new, prior)
