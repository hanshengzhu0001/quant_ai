"""Quick cross-sectional validation on a broad ETF universe (ADR 0066).

Signals are textbook definitions fixed before any download; nothing is tuned here.
Each Friday close ranks the universe; returns run from the next open to the following
week's next open. Reported: weekly rank IC, top-minus-bottom tercile spread net of
costs, and circular 8-week block-bootstrap intervals, by registered sub-period.

    python -B -m quant_ai.xs_study fetch      # one content-addressed snapshot
    python -B -m quant_ai.xs_study evaluate
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_ai.model_desk import persist

ROOT = Path("artifacts/xs_study/etf_v1")
# All listed before 2007-01-01; chosen by asset class, not by performance.
UNIVERSE = [
    # US size and sectors
    "SPY", "QQQ", "IWM", "DIA", "MDY",
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
    # Developed and emerging countries
    "EWA", "EWC", "EWG", "EWH", "EWJ", "EWS", "EWT", "EWU", "EWW", "EWZ",
    "EWY", "EWP", "EWQ", "EWI", "EWL", "EWD", "EWN", "EWM", "EZA", "EEM",
    "EFA", "FXI", "ILF",
    # Rates and credit
    "TLT", "IEF", "SHY", "LQD", "TIP", "AGG",
    # Real assets
    "GLD", "SLV", "DBC", "USO", "IYR", "VNQ",
]  # fmt: skip
START, END = "2006-01-01", "2026-12-01"
PERIODS = {"2008_2016": ("2008-01-01", "2017-01-01"), "2017_2026": ("2017-01-01", "2026-12-01")}
COST_BPS = 10  # per side, applied to one-way turnover of each leg
BLOCK = 8


def fetch():
    import yfinance as yf

    bars = yf.download(
        UNIVERSE, start=START, end=END, auto_adjust=False, actions=False, progress=False
    )
    frame = bars[["Open", "Close", "Adj Close"]].stack(level=1, future_stack=True)
    frame = frame.rename_axis(["Date", "Ticker"]).reset_index().dropna()
    frame["Date"] = frame.Date.dt.strftime("%Y-%m-%d")
    payload = frame.to_csv(index=False).encode()
    out = ROOT / "inputs" / (hashlib.sha256(payload).hexdigest() + ".csv")
    persist(out, payload)
    return out


def panels(raw):
    frame = pd.read_csv(io.BytesIO(raw))
    factor = frame["Adj Close"] / frame.Close
    frame["AdjOpen"] = frame.Open * factor
    close = frame.pivot(index="Date", columns="Ticker", values="Adj Close").sort_index()
    open_ = frame.pivot(index="Date", columns="Ticker", values="AdjOpen").sort_index()
    close.index = open_.index = pd.DatetimeIndex(close.index)
    return close, open_


def signals(close):
    daily = close.pct_change(fill_method=None)
    return {
        "momentum_12_1": close.shift(21) / close.shift(252) - 1,
        "reversal_1w": -(close / close.shift(5) - 1),
        "low_vol_63": -daily.rolling(63).std(),
        "trend_200": close / close.rolling(200).mean() - 1,
    }


def weekly_frame(close, open_):
    dates = close.index
    # Last session of each exchange week.
    fridays = dates[~pd.Series(dates.to_period("W-FRI")).duplicated(keep="last").to_numpy()]
    position = {d: i for i, d in enumerate(dates)}
    entry = [dates[position[d] + 1] if position[d] + 1 < len(dates) else None for d in fridays]
    weeks = pd.DataFrame({"entry": entry}, index=fridays).dropna()
    weeks["exit"] = weeks.entry.shift(-1)
    weeks = weeks.dropna()
    forward = pd.DataFrame(
        open_.loc[weeks.exit].to_numpy() / open_.loc[weeks.entry].to_numpy() - 1,
        index=weeks.index,
        columns=open_.columns,
    )
    return weeks, forward


def tercile_weights(score):
    ranks = score.rank(axis=1, pct=True)  # cross-sectional, within each week
    long = ranks.gt(2 / 3).astype(float)
    short = ranks.le(1 / 3).astype(float)
    return long.div(long.sum(axis=1), axis=0), short.div(short.sum(axis=1), axis=0)


def block_ci(values, *, draws=5000, seed=7, scale=52):
    x = np.asarray(values, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(draws, (n + BLOCK - 1) // BLOCK))
    idx = ((starts[..., None] + np.arange(BLOCK)) % n).reshape(draws, -1)[:, :n]
    return (np.quantile(x[idx].mean(axis=1), [0.025, 0.975]) * scale).tolist()


def evaluate(close, open_):
    weeks, forward = weekly_frame(close, open_)
    report = {}
    for name, panel in signals(close).items():
        score = panel.reindex(weeks.index)
        valid = score.notna() & forward.notna()
        score, fwd = score.where(valid), forward.where(valid)
        enough = valid.sum(axis=1) >= 20
        score, fwd = score[enough], fwd[enough]
        ic = score.rank(axis=1).corrwith(fwd.rank(axis=1), axis=1)
        long, short = tercile_weights(score)
        gross = (long * fwd).sum(axis=1) - (short * fwd).sum(axis=1)
        turnover = long.fillna(0).diff().abs().sum(axis=1) + short.fillna(0).diff().abs().sum(
            axis=1
        )
        net = gross - turnover.fillna(0) * COST_BPS / 1e4
        universe = fwd.mean(axis=1)
        report[name] = {}
        for period, bounds in PERIODS.items():
            a, b = map(pd.Timestamp, bounds)
            ic_p = ic[(ic.index >= a) & (ic.index < b)].dropna()
            net_p = net[(net.index >= a) & (net.index < b)]
            names = valid[enough].sum(axis=1)
            report[name][period] = dict(
                weeks=len(net_p),
                mean_names=float(names[(names.index >= a) & (names.index < b)].mean()),
                ic_mean=float(ic_p.mean()),
                ic_t=float(ic_p.mean() / ic_p.std() * np.sqrt(len(ic_p))),
                ic_ci95=[v / 52 for v in block_ci(ic_p)],
                spread_net_annual_pct=float(net_p.mean() * 5200),
                spread_net_annual_ci95_pct=[v * 100 for v in block_ci(net_p)],
                spread_net_sharpe=float(net_p.mean() / net_p.std() * np.sqrt(52)),
                weekly_turnover=float(turnover[net_p.index].mean()),
                universe_equal_weight_annual_pct=float(
                    universe[(universe.index >= a) & (universe.index < b)].mean() * 5200
                ),
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fetch", "evaluate"])
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    if args.mode == "fetch":
        print(fetch())
        return
    path = args.snapshot or max((ROOT / "inputs").glob("*.csv"), key=lambda p: p.stat().st_mtime)
    raw = path.read_bytes()
    close, open_ = panels(raw)
    report = dict(
        snapshot=dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest()),
        universe=UNIVERSE,
        cost_bps_per_side=COST_BPS,
        signals=evaluate(close, open_),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    out_raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    out = ROOT / f"report-{hashlib.sha256(out_raw).hexdigest()[:16]}.json"
    persist(out, out_raw)
    print(json.dumps(report["signals"], indent=2))
    print(out)


if __name__ == "__main__":
    main()
