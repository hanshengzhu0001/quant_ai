"""Refresh sealed paper books and reconcile each day's adaptive versus router P&L."""

import io
import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

from quant_ai.desk_attribution import ROOT, digest, save
from quant_ai.desk_glm_policy import exposure_split
from quant_ai.desk_observations import latest_close


def daily_comparison(score, bars):
    prices = bars.set_index("Date")
    by_method = {}
    for name, book in score["methods"].items():
        orders = {w["entry"]: w for w in score["weekly"] if w["method"] == name and w["entry"]}
        previous_nav = score["initial_cash"]
        days = {}
        for mark in book["daily_ledger"]:
            date = mark["date"]
            bar = prices.loc[date]
            order = orders.get(date)
            fee = order["fee"] if order else 0.0
            slip = order["slippage"] if order else 0.0
            overnight = mark["pretrade_open_nav"] - previous_nav
            intraday = mark["shares"] * (bar.Close - bar.Open)
            net = overnight + intraday - fee - slip
            if not math.isclose(net, mark["daily_pnl"], abs_tol=1e-7, rel_tol=0):
                raise ValueError(f"Unreconciled daily P&L for {name} on {date}")
            days[date] = dict(
                overnight_including_entitlements=overnight,
                open_to_close=intraday,
                fee=fee,
                slippage=slip,
                net_pnl=net,
                nav=mark["nav"],
                shares=mark["shares"],
            )
            previous_nav = mark["nav"]
        by_method[name] = days
    comparisons = {}
    for day, book in by_method["adaptive"].items():
        router = by_method["router"][day]
        comparisons[day] = {
            key: book[key] - router[key]
            for key in (
                "overnight_including_entitlements",
                "open_to_close",
                "fee",
                "slippage",
                "net_pnl",
                "nav",
            )
        }
    return dict(
        books=by_method,
        adaptive_minus_router=comparisons,
        adaptive_minus_router_exposure_split=exposure_legs(by_method, prices),
    )


def exposure_legs(by_method, prices):
    """Cumulative adaptive-minus-router market P&L split into static exposure and timing.

    With one instrument, any single day's difference is exactly share gap times the price
    move, so a daily "skill residual" is always zero. Skill can only show up over time as
    covariance between the exposure gap and subsequent moves. Legs: prior-close to open on
    prior shares, then open to close on post-trade shares. Costs and entitlements are kept
    outside the split.
    """
    days = sorted(by_method["adaptive"])
    gaps, moves = [], []
    previous = None
    for day in days:
        bar = prices.loc[day]
        gap = by_method["adaptive"][day]["shares"] - by_method["router"][day]["shares"]
        if previous is not None:
            prior_gap, prior_close = previous
            gaps.append(prior_gap * prior_close)
            moves.append(bar.Open / prior_close - 1)
        gaps.append(gap * bar.Open)
        moves.append(bar.Close / bar.Open - 1)
        previous = (gap, bar.Close)
    net = sum(by_method["adaptive"][d]["net_pnl"] - by_method["router"][d]["net_pnl"] for d in days)
    split = exposure_split(gaps, moves)
    costs = sum(
        by_method["adaptive"][d]["fee"]
        + by_method["adaptive"][d]["slippage"]
        - by_method["router"][d]["fee"]
        - by_method["router"][d]["slippage"]
        for d in days
    )
    return dict(
        legs=split["n"],
        market=split["total"],
        static_exposure=split["static"],
        timing=split["timing"],
        costs=costs,
        entitlements_and_rounding=net - split["total"] + costs,
        net=net,
    )


def main():
    day = latest_close(pd.Timestamp.now(tz="UTC"))
    folder = ROOT / "forward_cash_v2"
    seals = {
        p.name: digest(p.read_bytes())
        for p in (ROOT / "four_books").glob("*.json")
        if p.stem <= day
    }
    if not seals:
        raise ValueError("No sealed decisions available")

    def current():
        for p in sorted(
            folder.glob(f"{day}-*.json"), key=lambda f: f.stat().st_mtime_ns, reverse=True
        ):
            if json.loads(p.read_bytes())["decision_hashes"] == seals:
                return p
        return None

    receipt = current()
    if receipt is None:
        subprocess.run(
            [sys.executable, "-B", "-m", "quant_ai.desk_attribution", "forward"],
            check=True,
            timeout=300,
        )
        receipt = current()
        if receipt is None:
            raise RuntimeError(f"Missing score for {day}")
    raw = receipt.read_bytes()
    score = json.loads(raw)
    source = Path(score["price_path"])
    payload = source.read_bytes()
    if digest(payload) != score["price_sha256"]:
        raise ValueError("Observed price hash changed")
    report = daily_comparison(score, pd.read_csv(io.BytesIO(payload)))
    report.update(
        as_of=day,
        score_path=str(receipt),
        score_sha256=digest(raw),
        pending=[
            r["decision_date"]
            for r in score["weekly"]
            if r["method"] == "adaptive" and r["status"] == "pending"
        ],
        missing_decision_weeks=score["missing_decision_weeks"],
    )
    output = ROOT / "daily_comparison" / receipt.name
    save(output, report)
    print(
        output,
        "pending:",
        report["pending"],
        "daily net adaptive minus router:",
        report["adaptive_minus_router"][day]["net_pnl"],
        "cumulative timing (exposure-neutral):",
        report["adaptive_minus_router_exposure_split"]["timing"],
    )


if __name__ == "__main__":
    main()
