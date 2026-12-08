"""Cross-sectional US stock signal study on CRSP monthly data (ADR 0067).

python -B -m quant_ai.crsp_study fetch      # needs WRDS access via ~/.pgpass
python -B -m quant_ai.crsp_study evaluate
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from quant_ai.model_desk import persist

ROOT = Path("artifacts/crsp_study/v1")
PERIODS = {"1965_1999": (1965, 1999), "2000_2014": (2000, 2014), "2015_2025": (2015, 2025)}
COST_BPS = 25
NW_LAGS = 6
QUERY = """
select permno, mthcaldt, mthret, mthprc, mthcap, primaryexch
from crsp.msf_v2
where mthcaldt between '1963-01-01' and '2025-12-31'
  and sharetype = 'NS' and securitytype = 'EQTY' and securitysubtype = 'COM'
  and usincflg = 'Y' and issuertype in ('ACOR', 'CORP')
  and primaryexch in ('N', 'A', 'Q') and conditionaltype in ('RW', 'NW')
  and tradingstatusflg = 'A'
"""


def fetch():
    import wrds

    db = wrds.Connection(wrds_username=os.environ.get("WRDS_USERNAME", "hanszhu0001"))
    try:
        frame = db.raw_sql(QUERY, date_cols=["mthcaldt"])
    finally:
        db.close()
    frame = frame.sort_values(["mthcaldt", "permno"]).reset_index(drop=True)
    path = ROOT / "inputs" / "msf_v2.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    final = path.with_name(f"msf_v2-{digest[:16]}.parquet")
    tmp.rename(final)
    (ROOT / "inputs" / "query.sql").write_text(QUERY)
    return final, len(frame)


def wide(frame):
    frame = frame.assign(month=frame.mthcaldt.dt.to_period("M"))
    # A permno can rarely appear twice in a month after filters; keep the last record.
    frame = frame.drop_duplicates(["permno", "month"], keep="last")
    ret = frame.pivot(index="month", columns="permno", values="mthret")
    prc = frame.pivot(index="month", columns="permno", values="mthprc").abs()
    cap = frame.pivot(index="month", columns="permno", values="mthcap")
    nyse = frame.pivot(index="month", columns="permno", values="primaryexch").eq("N")
    return ret, prc, cap, nyse


def universe(ret, prc, cap, nyse):
    cutoff = cap.where(nyse).quantile(0.2, axis=1)
    return prc.ge(5) & cap.ge(cutoff, axis=0) & ret.notna() & cap.gt(0)


def signals(ret, cap):
    # Missing months stay missing; windows require enough observations.
    log1 = np.log1p(ret)
    mom = np.expm1(log1.shift(1).rolling(11, min_periods=10).sum())
    return {
        "momentum_12_2": mom,
        "reversal_1m": -ret,
        "low_vol_36": -ret.rolling(36, min_periods=24).std(),
        "size": -np.log(cap),
    }


def newey_west_t(x, lags=NW_LAGS):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n))


def capm_alpha(y, market):
    y, m = np.asarray(y, float), np.asarray(market, float)
    ok = ~(np.isnan(y) | np.isnan(m))
    y, m = y[ok], m[ok]
    beta = np.cov(y, m)[0, 1] / m.var(ddof=1)
    resid = y - beta * m
    return float(resid.mean()), newey_west_t(resid), float(beta)


def decile_legs(score, members, cap, weighting):
    ranks = score.where(members).rank(axis=1, pct=True)
    legs = {}
    for name, mask in (("long", ranks.gt(0.9)), ("short", ranks.le(0.1))):
        base = cap.where(mask) if weighting == "value" else mask.astype(float).where(mask)
        legs[name] = base.div(base.sum(axis=1), axis=0).fillna(0.0)
    return legs


def leg_returns(weights, nxt):
    """Leg return in t+1, and turnover entering t+1 relative to the drifted prior weights."""
    gross = (weights * nxt.fillna(0.0)).sum(axis=1)
    drifted = weights.shift(1).mul(1 + nxt.shift(1).fillna(0.0)).fillna(0.0)
    drifted = drifted.div(drifted.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    turnover = weights.sub(drifted).abs().sum(axis=1)
    return gross, turnover


def evaluate(frame):
    ret, prc, cap, nyse = wide(frame)
    members = universe(ret, prc, cap, nyse)
    nxt = ret.shift(-1)
    missing_next = int((members & nxt.isna()).sum().sum() - members.iloc[-1].sum())
    market = (cap.where(members) * nxt.fillna(0)).sum(axis=1) / cap.where(members).sum(axis=1)
    report = dict(
        members_per_month_mean=float(members.sum(axis=1).loc["1965":].mean()),
        missing_next_return_counted_as_zero=missing_next,
        cost_bps_per_side=COST_BPS,
        signals={},
    )
    for name, panel in signals(ret, cap).items():
        score = panel.where(members)
        ic = score.rank(axis=1).corrwith(nxt.where(members).rank(axis=1), axis=1)
        out = {}
        for weighting in ("value", "equal"):
            legs = decile_legs(score, members, cap, weighting)
            (gl, tl), (gs, ts) = (leg_returns(legs[k], nxt) for k in ("long", "short"))
            out[weighting] = dict(
                gross=gl - gs, net=gl - gs - (tl + ts) * COST_BPS / 1e4, to=tl + ts
            )
        report["signals"][name] = {}
        for period, (a, b) in PERIODS.items():
            # Signal month t; the last t with an observed t+1 return is 2025-11.
            end = min(pd.Period(f"{b}-12", "M"), pd.Period("2025-11", "M"))
            sl = slice(pd.Period(f"{a}-01", "M"), end)
            row = dict(
                months=int(ic.loc[sl].notna().sum()),
                ic_mean=float(ic.loc[sl].mean()),
                ic_nw_t=newey_west_t(ic.loc[sl]),
            )
            for weighting, s in out.items():
                net = s["net"].loc[sl]
                alpha, alpha_t, beta = capm_alpha(net, market.loc[sl])
                row[weighting] = dict(
                    gross_annual_pct=float(s["gross"].loc[sl].mean() * 1200),
                    net_annual_pct=float(net.mean() * 1200),
                    net_nw_t=newey_west_t(net),
                    net_sharpe=float(net.mean() / net.std() * np.sqrt(12)),
                    capm_alpha_annual_pct=alpha * 1200,
                    capm_alpha_nw_t=alpha_t,
                    beta=beta,
                    monthly_turnover=float(s["to"].loc[sl].mean()),
                )
            report["signals"][name][period] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fetch", "evaluate"])
    args = parser.parse_args()
    if args.mode == "fetch":
        path, rows = fetch()
        print(path, rows)
        return
    path = max((ROOT / "inputs").glob("msf_v2-*.parquet"), key=lambda p: p.stat().st_mtime)
    raw = path.read_bytes()
    report = evaluate(pd.read_parquet(path))
    report.update(
        input=dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest()),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    out_raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    out = ROOT / f"report-{hashlib.sha256(out_raw).hexdigest()[:16]}.json"
    persist(out, out_raw)
    print(out)


if __name__ == "__main__":
    main()
