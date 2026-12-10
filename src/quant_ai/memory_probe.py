"""ADR 0078: per-call GLM memory probes for the 2024 holdout.

    python -m quant_ai.memory_probe tickers        # CRSP ticker on d0 (WRDS, Duo)
    python -m quant_ai.memory_probe recall         # y24 calls + 300 h26 placebo calls
    python -m quant_ai.memory_probe identify       # 500 random y24 masked texts
    python -m quant_ai.memory_probe summary        # rates only; no returns
"""

import argparse
import json
import math
import os
import re
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd

from quant_ai import call_study_v2 as v2
from quant_ai.call_study import ROOT, load_texts

TICKERS = ROOT / "tickers-y24.parquet"
RECALL = ROOT / "probe-recall.jsonl"
IDENTIFY = ROOT / "probe-identify.jsonl"
URL = "https://litellm.parcc.upenn.edu/v1/chat/completions"
LABELS = ("up", "down", "unknown")
RECALL_Q = (
    "Over the 20 trading days after {d0}, did {company} ({ticker}) stock beat the S&P 500? "
    "If you do not recall, answer unknown. Respond with one word: up, down, or unknown."
)
IDENTIFY_Q = (
    "Below is an anonymized earnings call. Name the company and the fiscal quarter and year. "
    "If you cannot tell, say unknown. Reply as JSON: "
    '{{"company": "...", "ticker": "...", "fiscal_quarter": "Qn YYYY"}}.\n\nCALL:\n{text}'
)
PLACEBO_N, IDENTIFY_N = 300, 500


def chat(key, content, max_tokens):
    body = {"model": "parcc/GLM", "temperature": 0, "max_tokens": max_tokens,
            "logprobs": True, "top_logprobs": 10,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]


def parse_recall(choice):
    """Final up/down/unknown word in the reply, and the probability of each label at that token."""
    text = (choice["message"].get("content") or "").strip().lower()
    words = re.findall(r"\b(up|down|unknown)\b", text)
    answer = words[-1] if words else "invalid"
    probs = {}
    toks = (choice.get("logprobs") or {}).get("content") or []
    hits = [i for i, t in enumerate(toks) if t["token"].strip().lower() in LABELS]
    if hits:
        for t in toks[hits[-1]]["top_logprobs"]:
            w = t["token"].strip().lower()
            if w in LABELS:
                probs[w] = probs.get(w, 0.0) + math.exp(t["logprob"])
    return answer, probs


def tickers():
    from quant_ai.call_study import connect

    ev = v2.events("y24")
    db = connect()
    names = db.raw_sql(
        "select permno, ticker, namedt, nameenddt from crsp.stocknames where permno in %(p)s",
        params={"p": tuple(int(p) for p in ev.permno.unique())}, date_cols=["namedt", "nameenddt"])
    m = ev[["transcriptid", "permno", "d0"]].merge(names, on="permno")
    m = m[(m.namedt <= m.d0) & (m.d0 <= m.nameenddt)].drop_duplicates("transcriptid")
    m[["transcriptid", "ticker"]].to_parquet(TICKERS)
    return len(m), len(ev)


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def run(path, jobs, fn, workers=12):
    done = {r["transcriptid"] for r in jsonl(path) if r.get("status") == "ok"}
    todo = [j for j in jobs if j["transcriptid"] not in done]
    lock = threading.Lock()

    def one(job):
        row = dict(job, started=datetime.now(timezone.utc).isoformat())
        try:
            row.update(fn(job), status="ok")
        except Exception as exc:  # recorded and retried next run
            row.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:160]}")
        with lock, path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    return len(todo)


def recall_jobs():
    y = v2.events("y24").merge(pd.read_parquet(TICKERS), on="transcriptid")
    p = pd.read_parquet(ROOT / "events-h26.parquet").sample(PLACEBO_N, random_state=78)
    jobs = [dict(transcriptid=int(r.transcriptid), sample="y24", d0=str(r.d0.date()),
                 company=r.companyname, ticker=r.ticker) for r in y.itertuples()]
    jobs += [dict(transcriptid=int(r.transcriptid), sample="placebo_h26", d0=str(r.d0.date()),
                  company=r.companyname, ticker=r.symbol) for r in p.itertuples()]
    return jobs


def recall(key):
    def fn(job):
        answer, probs = parse_recall(chat(key, RECALL_Q.format(**job), 1500))
        return dict(answer=answer, known=int(answer in ("up", "down")), probs=probs)

    return run(RECALL, recall_jobs(), fn)


def identify(key):
    texts = load_texts()
    y = v2.events("y24").sample(IDENTIFY_N, random_state=78)

    def fn(job):
        reply = chat(key, IDENTIFY_Q.format(text=texts[job["transcriptid"]]), 2000)
        return dict(reply=(reply["message"].get("content") or "")[-400:])

    jobs = [dict(transcriptid=int(r.transcriptid), company=r.companyname, d0=str(r.d0.date()))
            for r in y.itertuples()]
    return run(IDENTIFY, jobs, fn)


def name_match(reply, company):
    """True if the guessed company shares a distinctive word (4+ letters) with the true name."""
    try:
        guess = json.loads(re.search(r"\{.*\}", reply, re.S).group(0)).get("company", "")
    except (AttributeError, ValueError):
        return False
    stop = {"inc", "corp", "corporation", "company", "holdings", "group", "the", "unknown"}
    words = lambda s: {w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in stop}
    return bool(words(guess) & words(company))


def summary():
    rec = pd.DataFrame([r for r in jsonl(RECALL) if r.get("status") == "ok"])
    out = {"recall_known_rate": rec.groupby("sample").known.mean().round(3).to_dict(),
           "recall_n": rec.groupby("sample").size().to_dict()}
    ids = [r for r in jsonl(IDENTIFY) if r.get("status") == "ok"]
    if ids:
        out["identify_rate"] = round(sum(name_match(r["reply"], r["company"]) for r in ids) / len(ids), 3)
        out["identify_n"] = len(ids)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["tickers", "recall", "identify", "summary"])
    args = parser.parse_args()
    if args.mode == "tickers":
        print("tickers for", *tickers())
    elif args.mode == "summary":
        print(json.dumps(summary(), indent=2))
    else:
        key = os.environ["COURSE_API_KEY"]
        print(args.mode, "ran", recall(key) if args.mode == "recall" else identify(key))


if __name__ == "__main__":
    main()
