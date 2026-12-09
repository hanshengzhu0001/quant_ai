"""Q3-2026 paper long-short book on the frozen call reader v2 (ADR 0070).

python -B -m quant_ai.call_paper_q3 build      # WRDS events + yfinance prices (needs Duo)
python -B -m quant_ai.call_study_v2 score --sample q3 [--retry-errors]
python -B -m quant_ai.call_paper_q3 evaluate --cut early|full
"""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from quant_ai.call_study import (
    CALLS_SQL,
    ROOT,
    add_sue,
    connect,
    membership,
    reaction_day,
    window_returns,
)
from quant_ai.model_desk import CAL, persist

Q3_EVENTS = ROOT / "events-q3.parquet"
Q3_DAILY = ROOT / "daily-q3.parquet"
SEASON = ("2026-10-01", "2026-11-30")  # reaction days
# Frozen from the 2026 dev + holdout reads (4,050), before any Q3 read: ~31% / ~33%.
SHORT_MAX, LONG_MIN = 53, 57
LAG, HOLD = 1, 20  # enter at the close of d0+1, hold 20 sessions
COST_BP = 10.0  # one-way, per unit of turnover, both legs
BORROW = 0.01 / 252  # short borrow per day on short gross
MIN_NAMES = 5  # flat unless each leg holds at least this many names


def build(season=SEASON, tag="q3", sue_window=("2026-09-20", "2026-12-05")):
    db = connect()
    start = (pd.Timestamp(season[0]) - pd.Timedelta(days=6)).date()
    sql = CALLS_SQL.replace("'2024-06-25'", f"'{start}'").replace("'2026-08-15'", f"'{season[1]}'")
    calls = db.raw_sql(sql, date_cols=["call_date"]).drop_duplicates("keydevid").copy()
    if calls.empty:  # ADR 0075: WRDS transcripts lag; nothing in the window yet
        raise SystemExit(f"no transcripts on WRDS for {season[0]}..{season[1]} yet")
    calls["permno"] = calls.permno.astype(int)
    calls["d0"] = [
        reaction_day(d.date(), t) for d, t in zip(calls.call_date, calls.call_time, strict=True)
    ]
    calls = calls[calls.d0.between(*season)]
    # Prior month-end universe; for 2026 calls the last stored month (2025-12), as before.
    calls["month"] = (calls.d0.dt.to_period("M") - 1).clip(upper=pd.Period("2025-12", "M"))
    calls = calls.merge(membership(calls.month), on=["month", "permno"], how="inner")
    calls = calls.sort_values("transcriptid").drop_duplicates(["permno", "d0"], keep="last")
    calls = add_sue(db, calls, window=sue_window)
    if season[1] <= CRSP_END:  # CRSP daily, delisting returns included; no ticker mapping
        calls["symbol"] = calls.permno.astype(str)
        daily = crsp_daily(db, calls.permno.unique(), season[0])
    else:
        tickers = db.raw_sql(
            """select permno, ticker from crsp.msf_v2
               where mthcaldt = '2025-12-31' and permno in %(p)s""",
            params={"p": tuple(int(p) for p in calls.permno.unique())},
        ).drop_duplicates("permno")
        tick = {p: t.replace(".", "-") for p, t in zip(tickers.permno, tickers.ticker, strict=True)}
        calls["symbol"] = calls.permno.map(tick)
        calls = calls[calls.symbol.notna()]
        daily = prices(sorted(set(calls.symbol) | {"SPY"}), start=season[0][:8] + "01")
    spy = daily["SPY"].dropna()
    rows = []
    for e in calls.itertuples():
        if e.symbol in daily:
            rows.append(
                dict(keydevid=e.keydevid, **window_returns(daily[e.symbol].dropna(), spy, e.d0))
            )
    calls = calls.merge(pd.DataFrame(rows), on="keydevid", how="left")
    calls["sample"] = tag
    calls.to_parquet(ROOT / f"events-{tag}.parquet")
    daily.to_parquet(ROOT / f"daily-{tag}.parquet")
    return calls, daily


CRSP_END = "2025-12-31"
SPY_PERMNO = 84398


def crsp_daily(db, permnos, start):
    frame = db.raw_sql(
        """select permno, dlycaldt, dlyret from crsp.dsf_v2
           where dlycaldt between %(a)s and %(b)s and permno in %(p)s""",
        params={
            "a": str((pd.Timestamp(start) - pd.Timedelta(days=10)).date()),
            "b": CRSP_END,
            "p": tuple(int(p) for p in set(permnos) | {SPY_PERMNO}),
        },
        date_cols=["dlycaldt"],
    )
    daily = frame.pivot(index="dlycaldt", columns="permno", values="dlyret").sort_index()
    daily.columns = ["SPY" if c == SPY_PERMNO else str(c) for c in daily.columns]
    return daily.astype(float)


def prices(symbols, start="2026-09-01"):
    import yfinance as yf

    px = yf.download(
        symbols,
        start=(pd.Timestamp(start) - pd.Timedelta(days=31)).date(),
        auto_adjust=True,
        progress=False,
    )["Close"]
    px.index = pd.DatetimeIndex(px.index.tz_localize(None) if px.index.tz else px.index)
    return px.pct_change(fill_method=None).iloc[1:]


def sides(probability):
    return np.where(probability >= LONG_MIN, 1, np.where(probability <= SHORT_MAX, -1, 0))


def complete_through(events, last_day, lag=LAG):
    """Events whose full holding window lies on or before last_day."""
    sessions = CAL.sessions_in_range(events.d0.min(), last_day)
    pos = pd.Series(np.arange(len(sessions)), index=sessions)
    idx = events.d0.map(pos)
    return events[(idx + lag + HOLD) <= len(sessions) - 1]


def book(events, daily, lag=LAG, cost_bp=COST_BP):
    """Daily calendar-time long-short book. Returns a frame of daily legs and costs."""
    days = daily.index
    pos = pd.Series(np.arange(len(days)), index=days)
    ev = events[events.side != 0].copy()
    ev = ev[ev.d0.isin(days) & ev.symbol.isin(daily.columns)]
    ev["entry"] = ev.d0.map(pos) + lag  # position set at this day's close
    prev = {1: pd.Series(dtype=float), -1: pd.Series(dtype=float)}
    rows = []
    for t in range(1, len(days)):
        active = ev[(ev.entry < t) & (ev.entry + HOLD >= t)]
        legs = {s: active[active.side == s] for s in (1, -1)}
        live = all(len(legs[s]) >= MIN_NAMES for s in (1, -1))
        row = dict(day=days[t], long_names=len(legs[1]), short_names=len(legs[-1]))
        turnover, ret = 0.0, {}
        for s in (1, -1):
            names = legs[s].keydevid.to_numpy() if live else np.array([], dtype=int)
            target = pd.Series(1.0 / len(names), index=names) if len(names) else pd.Series()
            turnover += target.sub(prev[s], fill_value=0).abs().sum()
            r = daily.iloc[t].reindex(legs[s].set_index("keydevid").symbol.reindex(names))
            r = pd.Series(r.to_numpy(), index=names).fillna(0.0)
            leg = float((target * r).sum())
            ret[s] = leg
            prev[s] = (target * (1 + r) / (1 + leg)) if len(names) else pd.Series(dtype=float)
        row.update(
            live=live,
            gross=ret[1] - ret[-1],
            cost=turnover * cost_bp / 1e4 + (BORROW if live else 0.0),
            turnover=turnover,
            spy=float(daily["SPY"].iloc[t]),
        )
        rows.append(row)
    out = pd.DataFrame(rows).set_index("day")
    out["net"] = out.gross - out.cost
    return out


def newey_west_t(x, lags):
    x = np.asarray(x, float)
    n, e = len(x), x - x.mean()
    var = e @ e / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n))


def summarize(b):
    """Statistics over the span from the first live day to the last trade (closing costs)."""
    if not b.live.any():
        return dict(live_days=0)
    active = b.index[b.live | (b.turnover > 0)]
    live = b.loc[b.index[b.live][0] : active[-1]]
    cum = (1 + live.net).cumprod()
    beta = np.polyfit(live.spy, live.net, 1)[0] if len(live) > 2 else np.nan
    return dict(
        live_days=int(live.live.sum()),
        span_days=len(live),
        first_live=str(live.index.min().date()),
        last_live=str(live.index.max().date()),
        mean_names_long=float(live.long_names.mean()),
        mean_names_short=float(live.short_names.mean()),
        gross_cum_pct=float(((1 + live.gross).prod() - 1) * 100),
        net_cum_pct=float((cum.iloc[-1] - 1) * 100),
        cost_cum_pct=float(live.cost.sum() * 100),
        mean_daily_turnover=float(live.turnover.mean()),
        net_ann_vol_pct=float(live.net.std() * np.sqrt(252) * 100),
        net_sharpe_ann=float(live.net.mean() / live.net.std() * np.sqrt(252)),
        net_newey_west_t=newey_west_t(live.net, HOLD),
        max_drawdown_pct=float((cum / cum.cummax() - 1).min() * 100),
        beta_to_spy=float(beta),
        # t >= 2 over these days needs at least this annualized Sharpe.
        sharpe_needed_for_t2=float(2 * np.sqrt(252 / len(live))),
    )


def evaluate(cut):
    from quant_ai import call_study_v2 as v2

    events = pd.read_parquet(Q3_EVENTS)
    daily = pd.read_parquet(Q3_DAILY)
    reads = pd.DataFrame(
        [
            dict(transcriptid=r["transcriptid"], prob=r["read"]["outperform_probability"])
            for r in v2.read_store()
            if r["status"] == "ok"
        ]
    ).drop_duplicates("transcriptid")
    events = events.merge(reads, on="transcriptid", how="inner")
    if cut == "early":
        events = complete_through(events, daily.index.max())
    events["side"] = sides(events.prob)
    primary = book(events, daily)
    same_day = book(events, daily, lag=0)
    double_cost = book(events, daily, cost_bp=2 * COST_BP)
    replication = v2.evaluate("q3", restrict=set(events.transcriptid))
    return dict(
        cut=cut,
        policy=v2.POLICY,
        thresholds=dict(short_max=SHORT_MAX, long_min=LONG_MIN),
        events_read=len(events),
        long_events=int((events.side == 1).sum()),
        short_events=int((events.side == -1).sum()),
        last_price_day=str(daily.index.max().date()),
        book=summarize(primary),
        book_enter_d0_close=summarize(same_day),
        book_double_cost=summarize(double_cost),
        replication=replication,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "evaluate"])
    parser.add_argument("--cut", choices=["early", "full"], default="early")
    args = parser.parse_args()
    if args.mode == "build":
        calls, daily = build()
        print(len(calls), "events;", calls.target_20.notna().sum(), "with 20d target;")
        print("prices through", daily.index.max().date())
        return
    report = evaluate(args.cut)
    raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    out = ROOT / f"report-q3-{args.cut}-{hashlib.sha256(raw).hexdigest()[:12]}.json"
    persist(out, raw)
    print(json.dumps(report, indent=2))
    print(out)


if __name__ == "__main__":
    main()
