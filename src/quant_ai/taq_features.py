"""ADR 0078 secondary: intraday features per 2024 call from WRDS TAQ (NBBO) and CRSP volume.

    python -m quant_ai.taq_features build      # needs WRDS (Duo); resumable by day

Features (computed without the read):
- post_call_ret: mid at the last quote before the call start -> d0 close mid, minus SPY over
  the same span. Calls outside the regular session use d0 open -> d0 close.
- abn_volume: log(d0 volume / median volume of the prior 20 sessions), CRSP daily.
- close_half_spread_bp: median NBBO half-spread 15:50-16:00 ET on the entry day (d0).
"""

import argparse

import numpy as np
import pandas as pd

from quant_ai import call_study_v2 as v2
from quant_ai.call_study import ROOT, connect

OUT = ROOT / "taq-y24.parquet"
TICKERS = ROOT / "tickers-y24.parquet"
OPEN, CLOSE = "09:30:00", "16:00:00"


def call_start_et(ev):
    t = pd.to_datetime(ev.call_date.dt.strftime("%Y-%m-%d") + " " + ev.call_time.astype(str))
    return t.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)


def mids(db, day, syms, start, end):
    """Midquote at the last NBBO before `end` (and after `start`) plus median half-spread in [start, end]."""
    table = f"taqm_{day[:4]}.complete_nbbo_{day.replace('-', '')}"
    q = f"""
      select sym_root,
             (array_agg((best_bid + best_ask) / 2 order by time_m desc))[1] as mid,
             percentile_cont(0.5) within group
               (order by (best_ask - best_bid) / nullif(best_ask + best_bid, 0) * 1e4) as half_bp
        from {table}
       where sym_root in %(s)s and sym_suffix is null
         and time_m >= %(a)s and time_m < %(b)s
         and best_bid > 0 and best_ask > best_bid
       group by sym_root"""
    return db.raw_sql(q, params={"s": tuple(syms), "a": start, "b": end}).set_index("sym_root")


def day_features(db, day, g):
    syms = sorted(set(g.ticker) | {"SPY"})
    close = mids(db, day, syms, "15:50:00", CLOSE)
    opn = mids(db, day, syms, OPEN, "09:35:00")
    rows = []
    for e in g.itertuples():
        start = e.start
        in_session = start.normalize() == e.d0 and OPEN <= start.strftime("%H:%M:%S") < CLOSE
        if in_session:
            pre = mids(db, day, [e.ticker, "SPY"], "04:00:00", start.strftime("%H:%M:%S"))
            a, sa = pre["mid"].get(e.ticker), pre["mid"].get("SPY")
        else:
            a, sa = opn["mid"].get(e.ticker), opn["mid"].get("SPY")
        b, sb = close["mid"].get(e.ticker), close["mid"].get("SPY")
        ok = all(v is not None and v > 0 for v in (a, b, sa, sb))
        rows.append(dict(
            transcriptid=e.transcriptid,
            post_call_ret=(b / a - sb / sa) if ok else np.nan,
            close_half_spread_bp=close["half_bp"].get(e.ticker, np.nan),
            in_session=in_session,
        ))
    return rows


def volumes(db, ev):
    v = db.raw_sql(
        "select permno, date, vol from crsp.dsf where permno in %(p)s and date between %(a)s and %(b)s",
        params={"p": tuple(int(p) for p in ev.permno.unique()), "a": "2023-11-15", "b": "2025-01-10"},
        date_cols=["date"])
    out = []
    for e in ev.itertuples():
        s = v[v.permno == e.permno].set_index("date").vol.sort_index()
        prior = s[s.index < e.d0].tail(20)
        today = s.get(e.d0)
        ok = today is not None and len(prior) >= 10 and prior.median() > 0 and today > 0
        out.append(dict(transcriptid=e.transcriptid,
                        abn_volume=float(np.log(today / prior.median())) if ok else np.nan))
    return pd.DataFrame(out)


def build():
    ev = v2.events("y24").merge(pd.read_parquet(TICKERS), on="transcriptid")
    ev["start"] = call_start_et(ev)
    db = connect()
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=["transcriptid"])
    todo = ev[~ev.transcriptid.isin(done.transcriptid)]
    parts = [done]
    for day, g in todo.groupby(todo.d0.dt.strftime("%Y-%m-%d")):
        try:
            parts.append(pd.DataFrame(day_features(db, day, g)))
        except Exception as exc:  # missing day table etc.; recorded as NaN features
            print(day, "skipped:", str(exc)[:120])
            continue
        if len(parts) % 20 == 0:
            pd.concat(parts).to_parquet(OUT)
    feats = pd.concat(parts).drop_duplicates("transcriptid")
    vol = volumes(db, ev)
    feats = feats.drop(columns=["abn_volume"], errors="ignore").merge(vol, on="transcriptid", how="left")
    feats.to_parquet(OUT)
    return feats.notna().mean().round(3).to_dict(), len(feats)


def main():
    argparse.ArgumentParser(description=__doc__).add_argument("mode", choices=["build"])
    print(build())


if __name__ == "__main__":
    main()
