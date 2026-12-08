import pandas as pd
import pytest

from quant_ai.desk_attribution import attribute
from quant_ai.desk_close import daily_comparison


def test_first_fill_and_overnight_incremental_pnl():
    days = ["2026-12-04", "2026-12-07", "2026-12-08"]
    bars = pd.DataFrame(
        dict(
            Date=days,
            Open=[100, 100, 104],
            High=[100, 102, 105],
            Low=[100, 100, 104],
            Close=[100, 102, 105],
            Dividends=0.0,
            **{"Stock Splits": 0.0},
        )
    )
    targets = pd.DataFrame(
        dict(trend=0.0, pullback=0.5, equal=0.25, constant_tilt=0.2, router=0.2, adaptive=0.3),
        index=[days[0]],
    )
    result = attribute(
        bars, targets, ["equal", "constant_tilt", "router", "adaptive"], dividends=[]
    )
    diff = daily_comparison(result, bars)["adaptive_minus_router"]
    assert diff[days[1]]["open_to_close"] == pytest.approx(20)
    assert diff[days[1]]["net_pnl"] == pytest.approx(20 - 1.00025)
    assert diff[days[2]]["overnight_including_entitlements"] == pytest.approx(20)
    assert diff[days[2]]["net_pnl"] == pytest.approx(30)
    assert diff[days[2]]["nav"] == pytest.approx(48.99975)
    result["methods"]["adaptive"]["daily_ledger"][1]["daily_pnl"] += 1
    with pytest.raises(ValueError, match="Unreconciled"):
        daily_comparison(result, bars)


def test_exposure_split_reconciles_to_net_difference():
    days = ["2026-12-04", "2026-12-07", "2026-12-08"]
    bars = pd.DataFrame(
        dict(
            Date=days,
            Open=[100, 100, 104],
            High=[100, 102, 105],
            Low=[100, 100, 104],
            Close=[100, 102, 105],
            Dividends=0.0,
            **{"Stock Splits": 0.0},
        )
    )
    targets = pd.DataFrame(
        dict(trend=0.0, pullback=0.5, equal=0.25, constant_tilt=0.2, router=0.2, adaptive=0.3),
        index=[days[0]],
    )
    result = attribute(
        bars, targets, ["equal", "constant_tilt", "router", "adaptive"], dividends=[]
    )
    split = daily_comparison(result, bars)["adaptive_minus_router_exposure_split"]
    assert split["market"] == pytest.approx(50)
    assert split["static_exposure"] + split["timing"] == pytest.approx(split["market"])
    assert split["market"] - split["costs"] == pytest.approx(split["net"])
    assert split["entitlements_and_rounding"] == pytest.approx(0)
