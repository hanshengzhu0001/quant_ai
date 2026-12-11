"""Does the call signal add to the factor model? And a repaired standalone call book (ADR 0073).

python -B -m quant_ai.call_overlay scores                         # factor scores, no WRDS
python -B -m quant_ai.call_reader_v3 build --sample h1_25         # WRDS (Duo)
python -B -m quant_ai.call_study_v2 score --sample h1_25 [--retry-errors]
python -B -m quant_ai.call_overlay evaluate --sample h1_25
"""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from quant_ai import call_reader_v3 as v3
from quant_ai import call_study_v2 as v2
from quant_ai import factor_model as fm
from quant_ai.call_study import ROOT
from quant_ai.model_desk import persist

SCORES = fm.ROOT / "scores-ew.parquet"
HOLD = 20
EARLY_CUTOFF_HOUR = 14  # calls starting before 14:00 ET on d0 (or before d0) enter at d0 close
BORROW = 0.01 / 252


def export_scores():
    p = fm.build()
    keep = p["members"].index >= pd.Period("2019-01", "M")
    score = sum(fm.SIGNS[k] * p["ranked"][k] for k in fm.FEATURES).loc[keep]
    score = fm.industry_neutral(score, p["industry"])
    large = p["cap"].ge(p["nyse_median"], axis=0)
    frame = pd.DataFrame(
        dict(
            factor_score=score.stack(),
            beta=p["beta"].loc[keep].stack(),
            large=large.loc[keep].stack(),
        )
    )
    frame.index.names = ["month", "permno"]
    frame = frame.reset_index()
    frame["month"] = frame.month.astype(str)
    frame.to_parquet(SCORES)
    return frame


def attach(events):
    """Point-in-time factor score, beta and size tier from the month before d0."""
    s = pd.read_parquet(SCORES)
    last = pd.Period(s.month.max(), "M")  # ADR 0074: 2026 events use the last stored month
    events = events.assign(month=(events.d0.dt.to_period("M") - 1).clip(upper=last).astype(str))
    events = events.merge(s, on=["month", "permno"], how="left")
    events["beta"] = events.beta.fillna(1.0)
    events["bp"] = np.where(events.large.fillna(False).astype(bool), 5.0, 10.0)
    t = pd.to_datetime(
        events.call_date.dt.strftime("%Y-%m-%d") + " " + events.call_time.astype(str)
    )
    t = t.dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    before = t.dt.tz_localize(None).dt.normalize() < events.d0
    early = (t.dt.tz_localize(None).dt.normalize() == events.d0) & (t.dt.hour < EARLY_CUTOFF_HOUR)
    events["lag"] = np.where(before | early, 0, 1)
    return events


def partial_test(data, controls):
    """Coefficient on the call signal with controls; permutation of its residual within weeks."""
    week = data.d0.dt.to_period("W")
    ranks = {c: data.groupby(week)[c].rank(pct=True) - 0.5 for c in ["call", *controls]}
    x = pd.DataFrame(ranks)
    y = data.target_20.clip(*data.target_20.quantile([0.01, 0.99])).to_numpy()
    weeks = week.astype(str).to_numpy()
    b, t = v2.clustered_ols(y, x[["call", *controls]].to_numpy(float), weeks)
    z = np.column_stack([np.ones(len(x)), x[controls].to_numpy(float)])
    resid_call = x.call.to_numpy() - z @ np.linalg.lstsq(z, x.call.to_numpy(), rcond=None)[0]
    resid_y = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    return dict(
        controls=controls,
        n=len(data),
        call_coef_pct=float(b[1] * 100),
        call_t=float(t[1]),
        partial_ic=float(np.corrcoef(resid_call, resid_y)[0, 1]),
        permutation_p_one_sided=v2.permutation_p(resid_y, resid_call, weeks),
        factor_coef_pct=float(b[2] * 100) if "factor_score" in controls else None,
        factor_t=float(t[2]) if "factor_score" in controls else None,
    )


def event_book(events, daily, slots=v3.SLOTS, cost_mult=1.0, hold=None):
    """Fixed slots; per-event entry lag; size-tiered costs; daily ex-ante beta hedge with SPY."""
    hold = HOLD if hold is None else hold
    days = daily.index
    pos = pd.Series(np.arange(len(days)), index=days)
    ev = events[(events.side != 0) & events.d0.isin(days) & events.symbol.isin(daily.columns)]
    ev = ev.assign(entry=ev.d0.map(pos) + ev.lag)
    value, rows = {}, []
    info = ev.set_index("keydevid")
    for t in range(1, len(days)):
        cost = 0.0
        for e in ev[ev.entry == t - 1].itertuples():
            value[e.keydevid] = e.side / slots
            cost += e.bp / 1e4 / slots
        for e in ev[ev.entry + hold == t - 1].itertuples():
            cost += abs(value.pop(e.keydevid, 0.0)) * e.bp / 1e4
        keys = list(value)
        w = np.array([value[k] for k in keys])
        r = daily.iloc[t].reindex(info.loc[keys, "symbol"]).fillna(0.0).to_numpy()
        book_beta = float(w @ info.loc[keys, "beta"].to_numpy()) if keys else 0.0
        spy = float(daily["SPY"].iloc[t])
        gross = float(w @ r) if keys else 0.0
        for k, ri in zip(keys, r, strict=True):
            value[k] *= 1 + ri
        short = float(-w[w < 0].sum()) if keys else 0.0
        cost = cost * cost_mult + short * BORROW
        rows.append(
            dict(
                day=days[t],
                names=len(keys),
                gross=gross,
                hedged=gross - book_beta * spy,
                cost=cost,
                spy=spy,
            )
        )
    out = pd.DataFrame(rows).set_index("day")
    out["net"] = out.hedged - out.cost
    return out


def book_summary(b):
    active = b[b.names > 0]
    if active.empty:
        return dict(active_days=0)
    span = b.loc[active.index[0] : active.index[-1]]
    cum = (1 + span.net).cumprod()
    return dict(
        active_days=len(span),
        gross_cum_pct=float(((1 + span.gross).prod() - 1) * 100),
        hedged_cum_pct=float(((1 + span.hedged).prod() - 1) * 100),
        cost_cum_pct=float(span.cost.sum() * 100),
        net_cum_pct=float((cum.iloc[-1] - 1) * 100),
        net_sharpe_ann=float(span.net.mean() / span.net.std() * np.sqrt(252)),
        realized_beta=float(np.polyfit(span.spy, span.net, 1)[0]),
        max_drawdown_pct=float((cum / cum.cummax() - 1).min() * 100),
    )


def evaluate(sample):
    reference = v3.load_reference()
    events = v2.events(sample).merge(v3.reads(), on="transcriptid", how="inner")
    daily = pd.read_parquet(ROOT / f"daily-{sample}.parquet")
    events = v3.complete_through(events, daily.index.max(), lag=1)
    events = attach(events)
    events["call"] = v3.composite(events, reference)
    events["side"] = v3.sides(events.call, reference)
    data = events.dropna(subset=["target_20", "reaction", "factor_score"])
    with_sue = data.dropna(subset=["sue"])
    book = event_book(events, daily)
    return dict(
        sample=sample,
        events_read=len(events),
        factor_coverage=float(events.factor_score.notna().mean()),
        share_d0_entry=float((events.lag == 0).mean()),
        primary=partial_test(with_sue, ["factor_score", "sue", "reaction"]),
        without_sue=partial_test(data, ["factor_score", "reaction"]),
        call_only=partial_test(data, ["reaction"]),
        factor_ic=float(data.factor_score.corr(data.target_20, method="spearman")),
        book=book_summary(book),
        book_double_cost=book_summary(event_book(events, daily, cost_mult=2.0)),
        book_all_next_day=book_summary(event_book(events.assign(lag=1), daily)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["scores", "evaluate", "evaluate-v2"])
    parser.add_argument("--sample", default="h1_25")
    args = parser.parse_args()
    if args.mode == "scores":
        print(len(export_scores()), "rows")
        return
    report = evaluate_v2_book(args.sample) if args.mode == "evaluate-v2" else evaluate(args.sample)
    raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    out = ROOT / f"report-{args.mode}-{args.sample}-{hashlib.sha256(raw).hexdigest()[:12]}.json"
    persist(out, raw)
    print(json.dumps(report, indent=2))
    print(out)



def evaluate_v2_book(sample="h26"):
    """ADR 0076: frozen v2 signal and ADR 0070 thresholds through the repaired book."""
    from quant_ai import call_paper_q3 as q3

    store = [r for r in v2.read_store() if r["status"] == "ok"]
    prob = pd.DataFrame(
        dict(transcriptid=r["transcriptid"], p=r["read"]["outperform_probability"]) for r in store
    ).drop_duplicates("transcriptid")
    events = v2.events(sample).merge(prob, on="transcriptid", how="inner")
    daily = pd.read_parquet(ROOT / f"daily-{sample}.parquet")
    events = attach(events)
    events["side"] = q3.sides(events.p)
    out = dict(sample=sample, events_read=len(events), long=int((events.side == 1).sum()),
               short=int((events.side == -1).sum()))
    data = events.assign(call=events.p).dropna(subset=["target_20", "reaction", "factor_score"])
    if len(data) > 50:  # ADR 0075 signal test: factor, SUE and reaction controls
        out["primary"] = partial_test(data.dropna(subset=["sue"]), ["factor_score", "sue", "reaction"])
        out["without_sue"] = partial_test(data, ["factor_score", "reaction"])
    for hold in (20, 60):
        pos = pd.Series(np.arange(len(daily.index)), index=daily.index)
        done = events[events.d0.map(pos) + 1 + hold <= len(daily.index) - 1]
        out[f"hold{hold}"] = book_summary(event_book(done, daily, hold=hold))
        out[f"hold{hold}_double_cost"] = book_summary(event_book(done, daily, cost_mult=2.0, hold=hold))
        out[f"hold{hold}_all_next_day"] = book_summary(event_book(done.assign(lag=1), daily, hold=hold))
    return out


if __name__ == "__main__":
    main()
