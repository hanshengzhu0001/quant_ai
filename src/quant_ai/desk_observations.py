"""Observed SPY sessions and issuer-reported cash distributions for paper accounting."""

import io
from urllib.request import urlopen

import pandas as pd
from openpyxl import load_workbook

from quant_ai.model_desk import CAL

ISSUER_URL = "https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx"


def latest_close(now):
    session = CAL.date_to_session(now.tz_convert("America/New_York").date(), direction="previous")
    if CAL.session_close(session) > now:
        session = CAL.previous_session(session)
    return session.date().isoformat()


def observed_bars(now):
    import yfinance as yf

    last = latest_close(now)
    end = (pd.Timestamp(last) + pd.Timedelta(days=1)).date().isoformat()
    bars = yf.Ticker("SPY").history(start="2018-01-02", end=end, auto_adjust=False, repair=False)
    if bars.empty or bars.index[-1].date().isoformat() != last:
        raise ValueError(f"Feed missing completed SPY session {last}")
    bars.index = bars.index.strftime("%Y-%m-%d")
    return bars.assign(Ticker="SPY").to_csv(index_label="Date").encode()


def observed_distributions():
    with urlopen(ISSUER_URL, timeout=30) as response:
        return response.read()


def distribution_schedule(payload, frame):
    """Match US SPY common cash distributions to raw feed on both date and amount."""
    from datetime import datetime

    with io.BytesIO(payload) as buf:
        book = load_workbook(buf, read_only=True, data_only=True)
        try:
            rows = book["dividend"].values
            header = next(rows)
            events = {}
            for row in rows:
                record = dict(zip(header, row, strict=True))
                if record["TICKER"] != "SPY" or record["CUSIP"] != "78462F103":
                    continue
                ex = datetime.strptime(record["EX-DATE"], "%m/%d/%Y").date().isoformat()
                if not frame.Date.iloc[0] <= ex <= frame.Date.iloc[-1]:
                    continue
                if ex in events or any(
                    float(record[key] or 0)
                    for key in ("SHORT TERM CAPITAL GAIN ($)", "LONG TERM CAPITAL GAIN ($)")
                ):
                    raise ValueError("Unsupported issuer distribution")
                pay = datetime.strptime(record["PAYABLE DATE"], "%m/%d/%Y").date().isoformat()
                events[ex] = dict(ex_date=ex, pay_date=pay, amount=float(record["DIVIDEND ($)"]))
        finally:
            book.close()
    feed = frame.set_index("Date").Dividends
    if set(feed[feed.ne(0)].index) != set(events) or any(
        abs(feed[ex] - event["amount"]) > 0.001 for ex, event in events.items()
    ):
        raise ValueError("Issuer and price feed disagree on SPY distributions")
    return list(events.values())


def missing_weeks(first, last, sealed, now):
    sessions = CAL.sessions_in_range(first, last)
    return [
        d.date().isoformat()
        for d in sessions
        if d.to_period("W-FRI") != CAL.next_session(d).to_period("W-FRI")
        and CAL.session_open(CAL.next_session(d)) <= now
        and d.date().isoformat() not in sealed
    ]
