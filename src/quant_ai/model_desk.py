"""SPY model allocation experiment and forward, paper-only target journal (ADR 0064)."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

from quant_ai import portfolio

VERSION = "spy-model-desk-v1"
CATALOG = Path(
    "artifacts/event_training/full_price_action_inventory_complete_20261115/raw_price_manifest.json"
)
MODELS = ("trend", "pullback")
COSTS = {"fee_bps": 5, "slippage_bps": 5}
CAL = xc.get_calendar("XNYS", start="1993-01-01")  # covers the pre-2018 holdout


def load_snapshot(path=None, *, payload=None, first="2018-01-02"):
    reference = None
    if path is None and payload is None:
        reference = json.loads(CATALOG.read_text())["prices"]["SPY"]
        path = Path(reference["path"])
    if payload is None:
        payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if reference and digest != reference["sha256"]:
        raise ValueError("SPY catalog hash mismatch")
    prices = pd.read_csv(io.BytesIO(payload))
    if reference is None and ("Ticker" not in prices or not prices.Ticker.eq("SPY").all()):
        raise ValueError("External snapshots must identify every row as SPY in Ticker")
    raw = prices[["Open", "High", "Low", "Close", "Adj Close"]]
    if not np.isfinite(raw).all().all() or (raw <= 0).any().any():
        raise ValueError("Invalid SPY price")
    dates = pd.DatetimeIndex(prices.Date)
    if dates.empty or not dates.equals(CAL.sessions_in_range(dates[0], dates[-1])):
        raise ValueError("Expected complete ordered XNYS sessions")
    if dates[0] != pd.Timestamp(first):
        raise ValueError(f"The frozen history starts on {first}")
    # Use one total-return price basis for the historical signal and simulation.
    # Uniform rescaling of a prefix cannot change these ratio-based signals.
    factor = prices["Adj Close"] / prices.Close
    if not np.isfinite(factor).all() or (factor <= 0).any():
        raise ValueError("Invalid price adjustment")
    for key in ("Open", "High", "Low", "Close"):
        prices[key] *= factor
    return prices, {"symbol": "SPY", "path": str(path), "sha256": digest}


def signals(series):
    return [
        {"decision_date": d, "action": "TARGET", "target_fraction": float(v)}
        for d, v in series.items()
    ]


def model_targets(prices):
    close = prices.set_index("Date").Close
    dates = pd.DatetimeIndex(close.index)
    sessions = CAL.sessions_in_range(dates[0], CAL.next_session(dates[-1]))
    weekly = sessions[:-1].to_period("W-FRI") != sessions[1:].to_period("W-FRI")
    trend = close.rolling(200).mean()
    weekly_dates = close.index[weekly & trend.notna()]
    targets = (
        pd.DataFrame(
            {
                "trend": (close > trend) * 0.5,
                "pullback": (close.pct_change(5) < 0) * 0.5,
            }
        )
        .loc[weekly_dates]
        .copy()
    )
    trailing = {}
    for name in MODELS:
        result = portfolio.simulate(prices, signals(targets[name]), **COSTS)
        nav = pd.DataFrame(result["ledger"]).set_index("date").nav
        trailing[name] = nav.pct_change(63).reindex(weekly_dates)
    # Require 63 sessions with both standalone models active for score attribution.
    first = close.index.get_loc(weekly_dates[0]) if len(weekly_dates) else len(close)
    targets = targets.loc[targets.index.isin(close.index[first + 63 :])].copy()
    for name in MODELS:
        targets[name + "_net_63"] = trailing[name].reindex(targets.index)
    delta = targets.trend_net_63 - targets.pullback_net_63
    targets["trend_weight"] = 0.5 + 0.1 * np.sign(delta)
    targets["adaptive"] = (
        targets.trend_weight * targets.trend + (1 - targets.trend_weight) * targets.pullback
    )
    targets["equal"] = (targets.trend + targets.pullback) / 2
    targets["fixed50"] = 0.5
    targets["cash"] = 0.0
    return targets


def persist(path, payload):
    """Publish a complete receipt once, including under concurrent reruns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(payload)
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Conflicting receipt at {path}") from None
    finally:
        temp.unlink()


def shadow_session(last_date, now):
    session = pd.Timestamp(last_date)
    upcoming = CAL.next_session(session)
    if session.to_period("W-FRI") == upcoming.to_period("W-FRI"):
        raise ValueError("Weekly decision requires the final session of the exchange week")
    if not CAL.session_close(session) <= now < CAL.session_open(upcoming):
        raise ValueError("Latest snapshot is outside the forward close-to-open window")
    return CAL.session_open(upcoming).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "shadow"])
    parser.add_argument("--spy-csv", type=Path, help="SPY daily OHLC and Adj Close from 2018-01-02")
    parser.add_argument("--out", type=Path, default=Path("artifacts/model_desk"))
    args = parser.parse_args()
    payload = None
    path = args.spy_csv
    if args.mode == "shadow":
        if path:
            payload = path.read_bytes()
        else:
            import yfinance as yf

            bars = yf.Ticker("SPY").history(start="2018-01-02", auto_adjust=False, repair=False)
            if bars.empty:
                raise ValueError("Current SPY feed returned no bars")
            bars.index = bars.index.strftime("%Y-%m-%d")
            payload = bars.assign(Ticker="SPY").to_csv(index_label="Date").encode()
        path = args.out / VERSION / "inputs" / (hashlib.sha256(payload).hexdigest() + ".csv")
    prices, source = load_snapshot(path, payload=payload)
    targets = model_targets(prices)
    report = {
        "version": VERSION,
        "mode": args.mode,
        "input": source,
        "costs_bps_per_side": COSTS,
        "code_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(portfolio.__file__))
        },
    }
    if args.mode == "shadow":
        last = prices.Date.iloc[-1]
        now = datetime.now(timezone.utc)
        execution = shadow_session(last, now)
        persist(path, payload)
        report.update(
            decision_session=last,
            observed_at=now.isoformat(),
            next_open=execution,
            target_fractions_and_scores=targets.loc[last].to_dict(),
            orders_sent=0,
        )
        path = args.out / VERSION / "shadow" / f"{last}.json"
        if path.exists():
            # First observation is the release clock. Never revise a sealed decision.
            report["observed_at"] = json.loads(path.read_text())["observed_at"]
    else:
        frame = prices.loc[prices.Date >= "2024-01-01"]
        targets = targets.loc[targets.index >= "2024-01-01"]
        if targets.empty:
            raise ValueError("No weekly decisions in the evaluation interval")
        runs = {
            name: portfolio.simulate(frame, signals(targets[name]), **COSTS)
            for name in (*MODELS, "equal", "adaptive", "fixed50", "cash")
        }
        report.update(
            start=frame.Date.iloc[0],
            end=frame.Date.iloc[-1],
            weekly_decisions=targets.rename_axis("session").reset_index().to_dict("records"),
            books=runs,
            independent=False,
        )
        path = args.out / VERSION / "replay" / f"{source['sha256']}.json"
        for run in runs.values():
            rows = pd.DataFrame(run["ledger"])
            run["metrics"]["mean_close_exposure"] = float((rows.market_value / rows.nav).mean())
        print(json.dumps({name: r["metrics"] for name, r in runs.items()}, indent=2))
    persist(path, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(path)


if __name__ == "__main__":
    main()
