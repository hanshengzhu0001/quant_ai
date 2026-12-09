"""ADR 0077: live paper trading of the frozen v2 call signal from a real-time transcript feed.

Daily, after the US close:
    python -m quant_ai.live_paper run        # discover calls, fetch, read, book paper entries
    python -m quant_ai.live_paper status     # counts only; never prints returns
Once, at the end of the window (ADR 0075):
    python -m quant_ai.live_paper evaluate

Transcripts come from Financial Modeling Prep (FMP_API_KEY in the environment or .env).
The ledger is append-only. An entry is booked at the first close after the read finished,
so every paper trade uses only information available at that time.
"""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from quant_ai import call_paper_q3 as q3
from quant_ai import call_study_v2 as v2
from quant_ai.call_study import GENERIC, MAX_CHARS, ROOT, anonymize

LIVE = Path("artifacts/live_paper/v1")
READS = LIVE / "reads.jsonl"
LEDGER = LIVE / "ledger.jsonl"
WINDOW = ("2026-12-01", "2027-03-31")
HOLD = 20
CAL = xcals.get_calendar("XNYS")
ET = "America/New_York"
FMP = "https://financialmodelingprep.com/stable"
SPEAKER = re.compile(r"^([A-Z][\w.'\- ]{1,60}):\s?(.*)$")


def fmp_key():
    key = os.environ.get("FMP_API_KEY")
    if not key and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("FMP_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("FMP_API_KEY is not set (environment or .env)")
    return key


def fmp(path, **params):
    import requests

    r = requests.get(f"{FMP}/{path}", params={**params, "apikey": fmp_key()}, timeout=60)
    r.raise_for_status()
    return r.json()


def universe():
    """Ticker -> (permno, company name) from the CRSP 2025-12 mapping used in ADR 0074/0076."""
    frames = [pd.read_parquet(ROOT / f"events-{s}.parquet") for s in ("h26", "q3")]
    u = pd.concat(frames).dropna(subset=["symbol"]).drop_duplicates("symbol", keep="last")
    return {s: (int(p), n) for s, p, n in zip(u.symbol, u.permno, u.companyname, strict=True)}


def compose_fmp(content, company, symbol):
    """FMP 'Speaker: text' lines -> the PREPARED REMARKS / Q&A layout of call_study.compose.

    Q&A starts at the first operator turn that mentions questions. In Q&A, a speaker the
    operator introduced (named in the operator's previous turn) is an analyst (Q); others answer (A).
    """
    turns, names = [], {company, symbol}
    for line in content.splitlines():
        m = SPEAKER.match(line.strip())
        if m:
            turns.append([m.group(1).strip(), m.group(2)])
            names.add(m.group(1).strip())
        elif turns:
            turns[-1][1] += "\n" + line
    names |= {w for w in re.split(r"[ ,.]+", company) if len(w) >= 4 and w[:1].isupper()}
    names -= GENERIC
    speech, qa, in_qa, last_op = [], [], False, ""
    for who, text in turns:
        if who.lower() == "operator":
            if re.search(r"question", text, re.I):
                in_qa = True
            last_op = text
            continue
        if not in_qa:
            speech.append(text)
        else:
            analyst = who.split()[0] in last_op or who in last_op
            qa.append(("Q: " if analyst else "A: ") + text)
    speech, qa = "\n".join(speech), "\n".join(qa)
    room = max(0, MAX_CHARS - len(qa) - 40)
    body = "PREPARED REMARKS:\n" + speech[:room] + "\n\nQ&A:\n" + qa[:MAX_CHARS]
    return anonymize(body, names)


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def calls_between(start, end):
    """Earnings events in [start, end] for universe names, from the FMP calendar."""
    u = universe()
    rows = fmp("earnings-calendar", **{"from": start, "to": end})
    out = [r for r in rows if r.get("symbol") in u]
    return pd.DataFrame(out) if out else pd.DataFrame(columns=["symbol", "date"])


def fiscal_quarter(symbol, date):
    """FMP transcript (year, quarter) whose call date is closest after the report date."""
    dates = fmp("earning-call-transcript-dates", symbol=symbol)
    best = None
    for d in dates:
        gap = (pd.Timestamp(d["date"]) - pd.Timestamp(date)).days
        if -1 <= gap <= 7 and (best is None or gap < best[0]):
            best = (gap, d["fiscalYear"] if "fiscalYear" in d else d["year"], d["quarter"])
    return best[1:] if best else None


def session_close_after(ts):
    """First XNYS session whose 16:00 ET close is after ts (tz-aware)."""
    day = ts.tz_convert(ET).normalize().tz_localize(None)
    for s in CAL.sessions_in_range(day, day + pd.Timedelta(days=10)):
        if CAL.session_close(s) > ts:
            return s
    raise ValueError(ts)


def run(generate, today=None):
    now = pd.Timestamp.now(tz="UTC")
    today = today or now.tz_convert(ET).date().isoformat()
    start = WINDOW[0]
    end = min(today, WINDOW[1])
    done = {(r["symbol"], r["report_date"]) for r in jsonl(READS)}
    u = universe()
    cal = calls_between((pd.Timestamp(end) - pd.Timedelta(days=14)).date().isoformat(), end)
    cal = cal[pd.to_datetime(cal.date) >= start]
    n_read = 0
    for e in cal.itertuples():
        if (e.symbol, e.date) in done:
            continue
        fq = fiscal_quarter(e.symbol, e.date)
        if fq is None:
            continue  # transcript not published yet; tried again next run
        tx = fmp("earning-call-transcript", symbol=e.symbol, year=fq[0], quarter=fq[1])
        if not tx:
            continue
        tx = tx[0]
        permno, name = u[e.symbol]
        text = compose_fmp(tx["content"], name, e.symbol)
        row = dict(
            symbol=e.symbol, permno=permno, report_date=e.date, call_date=tx.get("date"),
            fiscal=list(fq), text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            fetched=datetime.now(timezone.utc).isoformat(), policy=v2.POLICY,
        )
        try:
            read, meta = generate(v2.PROMPT + text)
            row.update(status="ok", read=read.model_dump(), **meta)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            row.update(status="error", error=str(exc)[:160])
        row["finished"] = datetime.now(timezone.utc).isoformat()
        append(READS, row)
        n_read += 1
        if row["status"] == "ok":
            book(row)
    return n_read


def book(row):
    """Paper entry at the first close after the read finished (and after the call itself)."""
    p = row["read"]["outperform_probability"]
    side = int(q3.sides(np.array([p]))[0])
    if side == 0:
        return
    after = max(pd.Timestamp(row["finished"]), pd.Timestamp(row["call_date"]).tz_localize(ET)
                if pd.Timestamp(row["call_date"]).tzinfo is None else pd.Timestamp(row["call_date"]))
    entry = session_close_after(after)
    sessions = CAL.sessions_in_range(entry, entry + pd.Timedelta(days=60))
    append(LEDGER, dict(
        symbol=row["symbol"], permno=row["permno"], side=side, probability=p,
        entry_date=entry.date().isoformat(), exit_date=sessions[HOLD].date().isoformat(),
        booked=datetime.now(timezone.utc).isoformat(), read_sha256=row["text_sha256"],
    ))


def status():
    reads, ledger = jsonl(READS), jsonl(LEDGER)
    today = pd.Timestamp.now(tz=ET).date().isoformat()
    ok = sum(r["status"] == "ok" for r in reads)
    open_ = sum(r["entry_date"] <= today < r["exit_date"] for r in ledger)
    return dict(reads=len(reads), ok=ok, errors=len(reads) - ok, trades=len(ledger),
                long=sum(r["side"] == 1 for r in ledger), short=sum(r["side"] == -1 for r in ledger),
                open_positions=open_, window=WINDOW)


def evaluate():
    """ADR 0075 judgement on the live ledger: same event book, costs and stress cases."""
    from quant_ai import call_overlay as o
    from quant_ai.call_paper_q3 import prices

    led = pd.DataFrame(jsonl(LEDGER))
    led["d0"] = pd.to_datetime(led.entry_date)
    daily = prices(sorted(set(led.symbol) | {"SPY"}), start=WINDOW[0])
    ev = o.attach(led.assign(keydevid=range(len(led)), call_date=led.d0,
                             call_time="12:00:00", lag=0)).assign(lag=0)
    last = daily.index[-1]
    ev = ev[pd.to_datetime(ev.exit_date) <= last]
    out = dict(trades=len(ev))
    for tag, kw in (("book", {}), ("double_cost", {"cost_mult": 2.0})):
        out[tag] = o.book_summary(o.event_book(ev, daily, **kw))
    return out


PARITY = LIVE / "parity.jsonl"


def parity(generate, n=60):
    """ADR 0077 gate: re-read n 2026 Apr-Aug calls from FMP text; compare with Capital IQ reads.

    Uses reads only, no returns. Pass: Spearman >= 0.7 and |mean difference| <= 2 points.
    """
    from scipy.stats import spearmanr

    store = {r["transcriptid"]: r["read"]["outperform_probability"]
             for r in v2.read_store() if r["status"] == "ok"}
    ev = pd.read_parquet(ROOT / "events-h26.parquet")
    ev = ev[ev.transcriptid.isin(store)].sample(n, random_state=77)
    done = {r["transcriptid"] for r in jsonl(PARITY)}
    for e in ev.itertuples():
        if e.transcriptid in done:
            continue
        fq = fiscal_quarter(e.symbol, e.call_date.date().isoformat())
        tx = fmp("earning-call-transcript", symbol=e.symbol, year=fq[0], quarter=fq[1]) if fq else []
        row = dict(transcriptid=int(e.transcriptid), symbol=e.symbol, capiq=store[e.transcriptid])
        if tx:
            try:
                read, _ = generate(v2.PROMPT + compose_fmp(tx[0]["content"], e.companyname, e.symbol))
                row["fmp"] = read.outperform_probability
            except (RuntimeError, ValueError, TimeoutError) as exc:
                row["error"] = str(exc)[:160]
        append(PARITY, row)
    rows = pd.DataFrame(jsonl(PARITY)).dropna(subset=["fmp"])
    rho = float(spearmanr(rows.capiq, rows.fmp).statistic)
    diff = float((rows.fmp - rows.capiq).mean())
    same_side = float((q3.sides(rows.fmp.to_numpy()) == q3.sides(rows.capiq.to_numpy())).mean())
    return dict(n=len(rows), spearman=rho, mean_diff=diff, same_side=same_side,
                passed=bool(rho >= 0.7 and abs(diff) <= 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["parity", "run", "status", "evaluate"])
    args = parser.parse_args()
    if args.mode == "status":
        print(json.dumps(status(), indent=2))
    elif args.mode in ("run", "parity"):
        key = os.environ.get("COURSE_API_KEY")
        if not key:
            raise SystemExit("COURSE_API_KEY is not set")
        if args.mode == "parity":
            print(json.dumps(parity(v2.reader(key)), indent=2))
        else:
            print("read", run(v2.reader(key)), "new calls;", json.dumps(status()))
    else:
        print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
