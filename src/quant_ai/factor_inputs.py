"""Fetch inputs for the multi-factor model (ADR 0072): industry, Compustat, I/B/E/S, links.

python -B -m quant_ai.factor_inputs     # one WRDS session (Duo); writes parquet files once
"""

from pathlib import Path

from quant_ai.call_study import connect

ROOT = Path("artifacts/factor_model/v1/inputs")
START = "1998-01-01"

QUERIES = {
    "names": """
        select permno, namedt, nameenddt, siccd from crsp.stocknames
    """,
    "funda": f"""
        select gvkey, datadate, at, ceq, seq, txditc, pstkrv, pstkl, pstk, revt, cogs,
               xsga, xint, sale, gp, lt
        from comp.funda
        where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
          and datadate >= '{START}'
    """,
    "ccm": """
        select gvkey, lpermno as permno, linkdt, linkenddt from crsp_a_ccm.ccmxpf_lnkhist
        where linktype in ('LU', 'LC') and linkprim in ('P', 'C')
    """,
    "ibes_links": """
        select ticker, permno, sdate, edate, score from wrdsapps.ibcrsphist where score <= 2
    """,
    "ibes_q": f"""
        select ticker, statpers, fpedats, medest, actual, anndats_act
        from ibes.statsum_epsus
        where fiscalp = 'QTR' and fpi = '6' and measure = 'EPS' and statpers >= '{START}'
          and anndats_act is not null and statpers < anndats_act
    """,
    "ibes_fy1": f"""
        select ticker, statpers, fpedats, medest, numest
        from ibes.statsum_epsus
        where fiscalp = 'ANN' and fpi = '1' and measure = 'EPS' and statpers >= '{START}'
    """,
}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    db = connect()
    for name, sql in QUERIES.items():
        out = ROOT / f"{name}.parquet"
        if out.exists():
            print(name, "exists")
            continue
        frame = db.raw_sql(sql)
        frame.to_parquet(out)
        print(name, len(frame))


if __name__ == "__main__":
    main()
