"""Call reader v3 (ADR 0071): stable sub-score composite and a fixed-slot book.

The LLM read is unchanged (call-reader-v2 prompt). v3 changes what is done with it:
a composite of four sub-scores, each placed on a frozen 2026 reference distribution,
and a book that trades each name only at entry and exit.

python -B -m quant_ai.call_reader_v3 freeze           # reference from 2026 reads (dev)
python -B -m quant_ai.call_reader_v3 build                # Q4 events (after WRDS has them)
python -B -m quant_ai.call_study_v2 score --sample q4 [--retry-errors]
python -B -m quant_ai.call_reader_v3 evaluate --sample q3|q4
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_ai import call_study_v2 as v2
from quant_ai.call_paper_q3 import HOLD, LAG, MIN_NAMES, complete_through, newey_west_t
from quant_ai.call_study import ROOT
from quant_ai.model_desk import persist

POLICY = "call-reader-v3"
FEATURES = (
    "outperform_probability",
    "guidance_vs_expectations",
    "margin_trend",
    "analyst_concern",
)
REFERENCE = Path("configs/call_reader_v3_reference.json")
DEV_END = "2026-11-30"  # every 2026 read up to here is development
HOLDOUT = ("2027-01-04", "2027-02-26")  # Q4-2026 season reaction days (ADR 0071)
HOLDOUT_SUE = ("2026-12-28", "2027-03-02")
HEDGE_BETA = 0.42  # frozen: beta of the Q3 development book to SPY
SLOTS = 200  # each position is 1/SLOTS of capital per leg; no rebalancing
COST_BP = 10.0
BORROW = 0.01 / 252


def reads():
    rows = [
        dict(transcriptid=r["transcriptid"], **{f: r["read"][f] for f in FEATURES})
        for r in v2.read_store()
        if r["status"] == "ok"
    ]
    return pd.DataFrame(rows).drop_duplicates("transcriptid")


def dev_reads():
    ev = pd.concat([v2.events("dev"), v2.events("holdout"), v2.events("q3")])
    ev = ev[ev.d0 <= DEV_END]
    return ev[["transcriptid", "d0"]].merge(reads(), on="transcriptid")


def mid_rank(reference, values):
    """Fraction of reference below each value plus half the fraction equal to it."""
    ref = np.sort(np.asarray(reference, float))
    lo = np.searchsorted(ref, values, side="left")
    hi = np.searchsorted(ref, values, side="right")
    return (lo + hi) / (2 * len(ref))


def composite(frame, reference):
    return sum(mid_rank(reference["values"][f], frame[f].to_numpy(float)) for f in FEATURES)


def freeze():
    dev = dev_reads()
    reference = dict(
        policy=POLICY,
        dev_end=DEV_END,
        n=len(dev),
        values={f: sorted(int(x) for x in dev[f]) for f in FEATURES},
    )
    score = composite(dev, reference)
    lo, hi = np.quantile(score, [1 / 3, 2 / 3])
    reference.update(short_max=float(lo), long_min=float(hi))
    if REFERENCE.exists():
        raise SystemExit(f"{REFERENCE} is frozen; delete it only with a new ADR")
    REFERENCE.write_text(json.dumps(reference, sort_keys=True) + "\n")
    return reference


def load_reference():
    return json.loads(REFERENCE.read_text())


def sides(score, reference):
    return np.where(
        score >= reference["long_min"], 1, np.where(score <= reference["short_max"], -1, 0)
    )


def book_fixed(events, daily, lag=LAG, cost_bp=COST_BP, slots=SLOTS):
    """Each position gets 1/slots of capital per leg at entry, drifts, and is closed after HOLD.

    No rebalancing, so each name trades twice. Flat days are those where either leg has fewer
    than MIN_NAMES names; positions are still held through them (no forced trades).
    """
    days = daily.index
    pos = pd.Series(np.arange(len(days)), index=days)
    ev = events[(events.side != 0) & events.d0.isin(days) & events.symbol.isin(daily.columns)]
    ev = ev.assign(entry=ev.d0.map(pos) + lag)
    value = {}  # keydevid -> current signed weight
    rows = []
    for t in range(1, len(days)):
        traded = 0.0
        for e in ev[ev.entry == t - 1].itertuples():  # opened at close of t-1
            value[e.keydevid] = e.side / slots
            traded += 1 / slots
        for e in ev[ev.entry + HOLD == t - 1].itertuples():  # closed at close of t-1
            traded += abs(value.pop(e.keydevid, 0.0))
        held = ev[ev.keydevid.isin(value)]
        r = daily.iloc[t].reindex(held.symbol).fillna(0.0).to_numpy()
        w = np.array([value[k] for k in held.keydevid])
        pnl = float(w @ r)
        for k, ri in zip(held.keydevid, r, strict=True):
            value[k] *= 1 + ri
        short_gross = float(-w[w < 0].sum())
        rows.append(
            dict(
                day=days[t],
                long_names=int((w > 0).sum()),
                short_names=int((w < 0).sum()),
                long_gross=float(w[w > 0].sum()),
                short_gross=short_gross,
                gross=pnl,
                turnover=traded,
                cost=traded * cost_bp / 1e4 + short_gross * BORROW,
                spy=float(daily["SPY"].iloc[t]),
            )
        )
    out = pd.DataFrame(rows).set_index("day")
    out["live"] = (out.long_names >= MIN_NAMES) & (out.short_names >= MIN_NAMES)
    out["net"] = out.gross - out.cost
    active = (out.long_names + out.short_names) > 0
    out["net_hedged"] = out.net - np.where(active, HEDGE_BETA * out.spy, 0.0)
    return out


def summarize(b, column="net"):
    active = b[(b.long_names + b.short_names > 0) | (b.turnover > 0)]
    if active.empty:
        return dict(active_days=0)
    span = b.loc[active.index[0] : active.index[-1]]
    net = span[column]
    cum = (1 + net).cumprod()
    return dict(
        active_days=len(span),
        first_day=str(span.index[0].date()),
        last_day=str(span.index[-1].date()),
        mean_long_gross=float(span.long_gross.mean()),
        mean_short_gross=float(span.short_gross.mean()),
        gross_cum_pct=float(((1 + span.gross).prod() - 1) * 100),
        cost_cum_pct=float(span.cost.sum() * 100),
        net_cum_pct=float((cum.iloc[-1] - 1) * 100),
        net_ann_vol_pct=float(net.std() * np.sqrt(252) * 100),
        net_sharpe_ann=float(net.mean() / net.std() * np.sqrt(252)),
        net_newey_west_t=newey_west_t(net, HOLD),
        max_drawdown_pct=float((cum / cum.cummax() - 1).min() * 100),
        beta_to_spy=float(np.polyfit(span.spy, net, 1)[0]),
        sharpe_needed_for_t2=float(2 * np.sqrt(252 / len(span))),
    )


def replication(events, reference):
    """ADR 0069 test, with the v3 composite in place of the probability."""
    data = events.dropna(subset=["target_20", "reaction"]).copy()
    data["score"] = composite(data, reference)
    week = data.d0.dt.to_period("W")
    data["signal"] = data.groupby(week).score.rank(pct=True) - 0.5
    data["reaction_pct"] = data.groupby(week).reaction.rank(pct=True) - 0.5
    controls = ["reaction_pct"]
    if data.sue.notna().mean() > 0.5:
        data = data.dropna(subset=["sue"])
        data["sue_pct"] = data.groupby(data.d0.dt.to_period("W")).sue.rank(pct=True) - 0.5
        controls = ["sue_pct", "reaction_pct"]
    y = data.target_20.clip(*data.target_20.quantile([0.01, 0.99])).to_numpy()
    weeks = data.d0.dt.to_period("W").astype(str).to_numpy()
    b, t = v2.clustered_ols(y, data[["signal", *controls]].to_numpy(float), weeks)
    terciles = pd.qcut(data.signal, 3, labels=["low", "mid", "high"])
    by = data.groupby(terciles, observed=True).target_20.mean() * 100
    return dict(
        evaluated=len(data),
        weeks=int(len(np.unique(weeks))),
        controls=controls,
        minimum_detectable_ic=v2.minimum_detectable_ic(len(data)),
        rank_ic=float(data.signal.corr(data.target_20, method="spearman")),
        permutation_p_one_sided=v2.permutation_p(y, data.signal.to_numpy(float), weeks),
        signal_coef_pct=float(b[1] * 100),
        signal_t=float(t[1]),
        mean_target_pct_by_signal_tercile={str(k): float(v) for k, v in by.items()},
    )


HOLDOUTS = {  # reaction days, I/B/E/S window
    "q4": (HOLDOUT, HOLDOUT_SUE),
    "h2_25": (("2025-07-01", "2025-11-28"), ("2025-06-25", "2025-12-02")),  # ADR 0071 addendum
    "s26": (("2026-08-15", "2026-09-30"), ("2026-08-10", "2026-10-06")),  # ADR 0078 addendum
    "y24": (("2024-01-02", "2024-12-31"), ("2023-12-27", "2025-01-06")),  # ADR 0078
    "live": (("2026-12-01", "2027-03-31"), ("2026-11-25", "2027-04-10")),  # ADR 0075
    "h26": (("2026-04-01", "2026-08-14"), ("2026-03-25", "2026-08-20")),  # ADR 0074
    "h1_25": (("2025-01-02", "2025-06-30"), ("2024-12-27", "2025-07-03")),  # ADR 0073
}


def evaluate(sample):
    reference = load_reference()
    events = v2.events(sample)
    daily = pd.read_parquet(ROOT / f"daily-{sample}.parquet")
    events = events.merge(reads(), on="transcriptid", how="inner")
    events = complete_through(events, daily.index.max())
    events["score"] = composite(events, reference)
    events["side"] = sides(events.score, reference)
    primary = book_fixed(events, daily)
    return dict(
        sample=sample,
        policy=POLICY,
        reference_n=reference["n"],
        thresholds=dict(short_max=reference["short_max"], long_min=reference["long_min"]),
        events_read=len(events),
        long_events=int((events.side == 1).sum()),
        short_events=int((events.side == -1).sum()),
        last_price_day=str(daily.index.max().date()),
        replication=replication(events, reference),
        book_hedged=summarize(primary, "net_hedged"),
        book_unhedged=summarize(primary),
        book_enter_d0_close=summarize(book_fixed(events, daily, lag=0), "net_hedged"),
        book_double_cost=summarize(book_fixed(events, daily, cost_bp=2 * COST_BP), "net_hedged"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "build", "evaluate"])
    parser.add_argument("--sample", default="q3")
    args = parser.parse_args()
    if args.mode == "build":  # holdout events: WRDS (Duo) + yfinance
        from quant_ai.call_paper_q3 import build

        season, sue_window = HOLDOUTS[args.sample]
        calls, daily = build(season, args.sample, sue_window)
        print(len(calls), "events;", calls.target_20.notna().sum(), "with 20d target")
        return
    if args.mode == "freeze":
        ref = freeze()
        print(ref["n"], "reads; short <=", ref["short_max"], "long >=", ref["long_min"])
        return
    report = evaluate(args.sample)
    raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    out = ROOT / f"report-v3-{args.sample}-{hashlib.sha256(raw).hexdigest()[:12]}.json"
    persist(out, raw)
    print(json.dumps(report, indent=2))
    print(out)


if __name__ == "__main__":
    main()
