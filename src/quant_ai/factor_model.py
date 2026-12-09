"""Multi-factor stock model with risk control and costs (ADR 0072).

Monthly CRSP universe of ADR 0067 (price >= $5, cap >= NYSE 20th percentile). Eleven standard
characteristics, ranked within month; a ridge combination refit each January on an expanding
window; industry-neutral scores; banded long-short deciles; ex-ante beta hedge; size-tiered
costs.

python -B -m quant_ai.factor_model evaluate
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_ai.crsp_study import capm_alpha, newey_west_t, universe, wide
from quant_ai.model_desk import persist

ROOT = Path("artifacts/factor_model/v1")
INPUTS = ROOT / "inputs"
MSF = Path("artifacts/crsp_study/v1/inputs/msf_v2-0708472f2a49e352.parquet")
FIRST = "2000-01-31"
DEV_END, VAL_END = "2014-12-31", "2024-12-31"
FEATURES = ("mom", "strev", "size", "vol", "beta", "bm", "op", "inv", "gp", "sue", "rev")
# Literature signs for the equal-weight baseline.
SIGNS = dict(mom=1, strev=-1, size=-1, vol=-1, beta=-1, bm=1, op=1, inv=-1, gp=1, sue=1, rev=1)
ENTER, EXIT = 0.10, 0.20  # banding: enter in top/bottom 10%, hold until outside 20%
COST_BP_LARGE, COST_BP_SMALL = 5.0, 10.0  # one-way, above / below NYSE median cap
RIDGE_ALPHA = 10.0
MIN_TRAIN_MONTHS = 60


# ------------------------------------------------------------------ characteristics


def month_end(s):
    return pd.to_datetime(s).dt.to_period("M")


def crsp_panel():
    frame = pd.read_parquet(MSF)
    frame = frame[frame.mthcaldt >= "1994-01-01"]
    ret, prc, cap, nyse = wide(frame)
    ret, prc, cap = ret.astype(float), prc.astype(float), cap.astype(float)
    members = universe(ret, prc, cap, nyse)
    mkt = (ret * cap.shift(1).where(members.shift(1, fill_value=False))).sum(axis=1) / cap.shift(
        1
    ).where(members.shift(1, fill_value=False)).sum(axis=1)
    return ret, prc, cap, nyse, members, mkt


def crsp_features(ret, cap, mkt):
    logret = np.log1p(ret.fillna(0))
    mom = np.expm1(logret.shift(2).rolling(11, min_periods=9).sum())
    vol = ret.rolling(12, min_periods=9).std()
    cov = ret.rolling(60, min_periods=24).cov(mkt)
    beta = cov.div(mkt.rolling(60, min_periods=24).var(), axis=0)
    return dict(mom=mom, strev=ret, size=np.log(cap), vol=vol, beta=beta)


def wide_asof(long, value, index, columns, max_age_months):
    """Long (permno, available month, value) -> wide, carried forward up to max_age_months."""
    long = long.dropna(subset=[value]).sort_values("month")
    long = long.drop_duplicates(["month", "permno"], keep="last")
    w = long.pivot(index="month", columns="permno", values=value)
    w = w.reindex(index.union(w.index)).ffill(limit=max_age_months).reindex(index)
    return w.reindex(columns=columns)


def compustat_features(index, columns, cap):
    f = pd.read_parquet(INPUTS / "funda.parquet")
    links = pd.read_parquet(INPUTS / "ccm.parquet")
    f["datadate"] = pd.to_datetime(f.datadate)
    pref = f.pstkrv.fillna(f.pstkl).fillna(f.pstk).fillna(0)
    se = f.seq.fillna(f.ceq + f.pstk.fillna(0)).fillna(f["at"] - f["lt"])
    f["be"] = se + f.txditc.fillna(0) - pref
    f["op_raw"] = (f.revt - f.cogs.fillna(0) - f.xsga.fillna(0) - f.xint.fillna(0)) / f.be
    f = f.sort_values(["gvkey", "datadate"])
    f["inv_raw"] = f.groupby("gvkey")["at"].pct_change(fill_method=None)
    f["gp_raw"] = f.gp.fillna(f.revt - f.cogs) / f["at"]
    links["linkdt"] = pd.to_datetime(links.linkdt)
    links["linkenddt"] = pd.to_datetime(links.linkenddt).fillna(pd.Timestamp("2099-12-31"))
    m = f.merge(links, on="gvkey")
    m = m[(m.datadate >= m.linkdt) & (m.datadate <= m.linkenddt)]
    m["permno"] = m.permno.astype(int)
    m["month"] = month_end(m.datadate) + 6  # six-month reporting lag
    out = {}
    for name, col in [("be", "be"), ("op", "op_raw"), ("inv", "inv_raw"), ("gp", "gp_raw")]:
        out[name] = wide_asof(m, col, index, columns, 12)
    be = out.pop("be")
    out["bm"] = (be.where(be > 0) / cap) * 1  # cap in same units as Compustat? ratio ranks only
    return out


def ibes_features(index, columns, prc):
    links = pd.read_parquet(INPUTS / "ibes_links.parquet")
    links["sdate"], links["edate"] = pd.to_datetime(links.sdate), pd.to_datetime(links.edate)
    links = links.sort_values("score")

    def attach(frame, date_col):
        m = frame.merge(links, on="ticker")
        asof = m[date_col].clip(upper=links.edate.max())
        m = m[(m.sdate <= m[date_col]) & (m.edate >= asof)]
        return m.drop_duplicates(["ticker", date_col, "fpedats"]).assign(
            permno=lambda x: x.permno.astype(int)
        )

    q = pd.read_parquet(INPUTS / "ibes_q.parquet")
    q["statpers"], q["anndats_act"] = pd.to_datetime(q.statpers), pd.to_datetime(q.anndats_act)
    q = q.sort_values("statpers").drop_duplicates(["ticker", "fpedats"], keep="last")
    q = attach(q, "anndats_act")
    q["surprise"] = q.actual - q.medest
    q["month"] = month_end(q.anndats_act)
    surprise = wide_asof(q, "surprise", index, columns, 2)
    a = pd.read_parquet(INPUTS / "ibes_fy1.parquet")
    a["statpers"] = pd.to_datetime(a.statpers)
    a["month"] = month_end(a.statpers)
    a = a.sort_values("statpers").drop_duplicates(["ticker", "month"], keep="last")
    a = a.sort_values(["ticker", "statpers"])
    a["lag_est"] = a.groupby(["ticker", "fpedats"]).medest.shift(3)
    a["revision"] = a.medest - a.lag_est
    a = attach(a, "statpers")
    revision = wide_asof(a, "revision", index, columns, 1)
    p = prc.abs().where(prc.abs() > 0)
    return dict(sue=surprise / p, rev=revision / p)


def industries(index, columns):
    names = pd.read_parquet(INPUTS / "names.parquet")
    names["namedt"] = pd.to_datetime(names.namedt)
    names["sic2"] = (pd.to_numeric(names.siccd, errors="coerce") // 100).astype("Int64")
    names["month"] = month_end(names.namedt)
    names = names.sort_values("namedt")
    return wide_asof(names.rename(columns={"sic2": "v"}), "v", index, columns, 10_000)


# ------------------------------------------------------------------------- model


def rank_panel(raw, members):
    """Within-month percentile among members, centred; missing -> 0 (neutral)."""
    x = raw.where(members)
    return (x.rank(axis=1, pct=True) - 0.5).fillna(0.0).where(members)


def stack(features, members, target):
    cols = {k: v.where(members).stack(future_stack=True) for k, v in features.items()}
    frame = pd.DataFrame(cols)
    frame["target"] = target.where(members).stack(future_stack=True)
    return frame.dropna(subset=list(features))


def ridge_scores(ranked, members, nxt_rank):
    """Refit each January on all prior months (target known), predict the year."""
    panel = stack(ranked, members, nxt_rank)
    months = panel.index.get_level_values(0)
    out = []
    coefs = {}
    for year in range(int(FIRST[:4]), 2026):
        start = pd.Period(f"{year}-01", "M")
        # The target of month m is m+1's return, known at the end of m+1 < start.
        train = panel[(months < start - 1) & panel.target.notna()]
        test = panel[(months >= start) & (months < start + 12)]
        if train.index.get_level_values(0).nunique() < MIN_TRAIN_MONTHS or test.empty:
            continue
        x, y = train[list(FEATURES)].to_numpy(), train.target.to_numpy()
        beta = np.linalg.solve(x.T @ x + RIDGE_ALPHA * np.eye(x.shape[1]), x.T @ y)
        coefs[year] = dict(zip(FEATURES, beta.round(4).tolist(), strict=True))
        out.append(pd.Series(test[list(FEATURES)].to_numpy() @ beta, index=test.index))
    score = pd.concat(out).unstack()
    return score.reindex(index=members.index, columns=members.columns), coefs


def industry_neutral(score, industry):
    s = score.stack(future_stack=True).dropna()
    ind = industry.stack(future_stack=True).reindex(s.index).fillna(-1)
    return (s - s.groupby([s.index.get_level_values(0), ind]).transform("mean")).unstack()


# ---------------------------------------------------------------------- portfolio


def banded_book(score, members, ret_next, cap, nyse_median, beta, mkt_next):
    """Monthly banded long-short with ex-ante beta hedge and size-tiered costs."""
    pct = score.where(members).rank(axis=1, pct=True)
    held = {1: set(), -1: set()}
    prev_w = pd.Series(dtype=float)
    rows = []
    for month in score.index:
        p = pct.loc[month].dropna()
        if len(p) < 100 or pd.isna(mkt_next.loc[month]):
            continue
        for side, enter, stay in ((1, p >= 1 - ENTER, p >= 1 - EXIT), (-1, p <= ENTER, p <= EXIT)):
            keep = {n for n in held[side] if stay.get(n, False)}
            held[side] = keep | set(p.index[enter])
        legs = {s: sorted(held[s]) for s in (1, -1)}
        if not legs[1] or not legs[-1]:
            continue
        w = pd.concat(
            [
                pd.Series(1 / len(legs[1]), index=legs[1]),
                pd.Series(-1 / len(legs[-1]), index=legs[-1]),
            ]
        )
        r = ret_next.loc[month].reindex(w.index).fillna(0.0)
        b = beta.loc[month].reindex(w.index).fillna(1.0)
        large = cap.loc[month].reindex(w.index) >= nyse_median.loc[month]
        bp = np.where(large, COST_BP_LARGE, COST_BP_SMALL)
        trade = w.sub(prev_w, fill_value=0).abs()
        cost = float((trade * pd.Series(bp, index=w.index).reindex(trade.index).fillna(10)).sum())
        cost /= 1e4
        book_beta = float((w * b).sum())
        gross = float((w * r).sum())
        hedged = gross - book_beta * mkt_next.loc[month]
        leg = {s: float((w[w * s > 0] * r[w * s > 0]).sum()) for s in (1, -1)}
        # Drift within each leg to month end; next month's trades are measured against this.
        drift = w * (1 + r)
        # Long leg grows by (1 + leg[1]); short leg value by (1 - leg[-1]) since leg[-1] = -r_S.
        prev_w = pd.concat([drift[w > 0] / (1 + leg[1]), drift[w < 0] / (1 - leg[-1])])
        rows.append(
            dict(
                month=month,
                gross=gross,
                hedged=hedged,
                net=hedged - cost,
                cost=cost,
                turnover=float(trade.sum()),
                ex_ante_beta=book_beta,
                n_long=len(legs[1]),
                n_short=len(legs[-1]),
                mkt=float(mkt_next.loc[month]),
            )
        )
    return pd.DataFrame(rows).set_index("month")


def summarize(book, ic):
    out = {}
    for name, (a, b) in dict(
        dev=("2000-01-01", DEV_END),
        validation=("2015-01-01", VAL_END),
        y2025=("2025-01-01", "2025-12-31"),
    ).items():
        x = book.loc[a:b]
        i = ic.loc[a:b].dropna()
        if x.empty:
            continue
        out[name] = dict(
            months=len(x),
            mean_ic=float(i.mean()),
            ic_t=float(i.mean() / i.std() * np.sqrt(len(i))) if len(i) > 2 else None,
            gross_ann_pct=float(x.gross.mean() * 1200),
            hedged_ann_pct=float(x.hedged.mean() * 1200),
            cost_ann_pct=float(x.cost.mean() * 1200),
            net_ann_pct=float(x.net.mean() * 1200),
            net_vol_ann_pct=float(x.net.std() * np.sqrt(12) * 100),
            net_sharpe=float(x.net.mean() / x.net.std() * np.sqrt(12)),
            net_nw_t=float(newey_west_t(x.net.to_numpy())),
            mean_turnover=float(x.turnover.mean()),
            realized_beta=float(np.polyfit(x.mkt, x.net, 1)[0]),
            **dict(
                zip(
                    ("net_capm_alpha_ann_pct", "net_capm_alpha_nw_t", "net_capm_beta"),
                    (lambda r: (r[0] * 1200, r[1], r[2]))(capm_alpha(x.net, x.mkt)),
                    strict=True,
                )
            ),
            gross_capm_alpha_ann_pct=float(capm_alpha(x.gross, x.mkt)[0] * 1200),
            mean_names=float((x.n_long + x.n_short).mean() / 2),
        )
    return out


def build():
    ret, prc, cap, nyse, members, mkt = crsp_panel()
    index, columns = ret.index, ret.columns
    raw = crsp_features(ret, cap, mkt)
    raw |= compustat_features(index, columns, cap)
    raw |= ibes_features(index, columns, prc)
    ranked = {k: rank_panel(raw[k], members) for k in FEATURES}
    ret_next = ret.shift(-1)
    nxt_rank = ret_next.where(members).rank(axis=1, pct=True) - 0.5
    nyse_median = cap.where(nyse).median(axis=1)
    return dict(
        ret=ret,
        cap=cap,
        members=members,
        mkt=mkt,
        ranked=ranked,
        ret_next=ret_next,
        nxt_rank=nxt_rank,
        nyse_median=nyse_median,
        beta=raw["beta"],
        industry=industries(index, columns),
        coverage={
            k: float(raw[k].where(members).notna().sum().sum() / members.sum().sum())
            for k in FEATURES
        },
    )


def models(p):
    ew = sum(SIGNS[k] * p["ranked"][k] for k in FEATURES)
    ridge, coefs = ridge_scores(p["ranked"], p["members"], p["nxt_rank"])
    return dict(equal_weight=ew, ridge=ridge), coefs


def evaluate():
    p = build()
    scores, coefs = models(p)
    report = dict(coverage=p["coverage"], ridge_coefficients=coefs, models={})
    keep = p["members"].index >= pd.Period(FIRST[:7], "M")
    for name, score in scores.items():
        score = industry_neutral(score.loc[keep], p["industry"])
        ic = score.corrwith(p["nxt_rank"].loc[keep], axis=1, method="spearman")
        book = banded_book(
            score,
            p["members"].loc[keep],
            p["ret_next"],
            p["cap"],
            p["nyse_median"],
            p["beta"],
            p["mkt"].shift(-1),
        )
        book = book[book.index < pd.Period("2025-12", "M")]
        report["models"][name] = summarize(book, ic)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["evaluate"])
    parser.parse_args()
    report = evaluate()
    raw = (json.dumps(report, indent=2, allow_nan=False, default=float) + "\n").encode()
    out = ROOT / f"report-{hashlib.sha256(raw).hexdigest()[:12]}.json"
    persist(out, raw)
    print(json.dumps(report["models"], indent=2))
    print(out)


if __name__ == "__main__":
    main()
