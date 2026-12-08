"""Separate as-traded fixed-window ledger: split shares, dividend receivable/pay cash."""

import math

import numpy as np


def simulate_cash(
    prices,
    orders,
    dividends,
    *,
    initial_cash=1250.0,
    buy_fraction=0.5,
    fee_bps=5.0,
    slippage_bps=5.0,
    weekly_targets=None,
    price_basis="as_traded_not_dividend_adjusted",
):
    if price_basis != "as_traded_not_dividend_adjusted":
        raise ValueError("cash dividends require non-dividend-adjusted execution prices")
    if not all(math.isfinite(v) for v in [initial_cash, buy_fraction, fee_bps, slippage_bps]):
        raise ValueError("nonfinite policy")
    if (
        initial_cash <= 0
        or not 0 <= buy_fraction <= 1
        or not 0 <= fee_bps < 10000
        or not 0 <= slippage_bps < 10000
    ):
        raise ValueError("invalid policy")
    frame = prices.copy()
    days = frame.Date.tolist()
    if not days or days != sorted(set(days)):
        raise ValueError("unsorted or duplicate price dates")
    for field in ["Open", "High", "Low", "Close", "Dividends", "Stock Splits"]:
        if field not in frame or not np.isfinite(frame[field].to_numpy(dtype=float)).all():
            raise ValueError("invalid price/action fields")
    if (frame[["Open", "High", "Low", "Close"]] <= 0).any().any() or (
        frame[["Dividends", "Stock Splits"]] < 0
    ).any().any():
        raise ValueError("nonpositive prices or negative action")
    if (
        (frame.High < frame[["Open", "Low", "Close"]].max(axis=1))
        | (frame.Low > frame[["Open", "High", "Close"]].min(axis=1))
    ).any():
        raise ValueError("inconsistent OHLC")
    entries = {}
    exits = {}
    last_exit = -1
    for order in sorted(orders, key=lambda r: r["entry_date"]):
        entry = days.index(order["entry_date"])
        exit_ = days.index(order["exit_date"])
        if entry == 0 or days[entry - 1] != order["decision_date"] or exit_ - entry != 6:
            raise ValueError("incorrect next-open seven-session execution")
        if entry <= last_exit:
            raise ValueError("overlapping windows")
        if order["action"] not in {"BUY", "CASH"}:
            raise ValueError("unknown action")
        if "target_fraction" in order:
            fraction = order["target_fraction"]
            if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("invalid target fraction")
            if order["action"] == "CASH" and fraction != 0:
                raise ValueError("CASH requires zero target fraction")
        entries[entry] = order
        exits[exit_] = order
        last_exit = exit_
    rebalances = {}
    if weekly_targets is not None:
        if orders:
            raise ValueError("Cannot mix fixed-window and weekly orders")
        for signal in weekly_targets:
            index = days.index(signal["decision_date"]) + 1
            target = signal["target_fraction"]
            if index in rebalances or not math.isfinite(target) or not 0 <= target <= 1:
                raise ValueError("Invalid weekly target")
            rebalances[index] = signal
    schedule = {}
    for event in dividends:
        if event["ex_date"] in schedule:
            raise ValueError("duplicate dividend ex-date")
        if (
            not math.isfinite(event["amount"])
            or event["amount"] <= 0
            or event["pay_date"] < event["ex_date"]
        ):
            raise ValueError("invalid dividend schedule")
        if days[0] <= event["pay_date"] <= days[-1] and event["pay_date"] not in days:
            raise ValueError("payment date not represented by trading calendar")
        schedule[event["ex_date"]] = event
    cash = float(initial_cash)
    shares = 0.0
    claims = []
    events = []
    trades = []
    ledger = []
    cumulative_accrual = 0.0
    cumulative_paid = 0.0
    fee = fee_bps / 10000
    slip = slippage_bps / 10000
    peak = initial_cash
    previous = initial_cash
    for i, bar in enumerate(frame.itertuples(index=False)):
        day = bar.Date
        split = float(frame.iloc[i]["Stock Splits"])
        distribution = float(frame.iloc[i]["Dividends"])
        if split:
            old = shares
            shares *= split
            events.append(
                {
                    "date": day,
                    "kind": "split",
                    "ratio": split,
                    "shares_before": old,
                    "shares_after": shares,
                }
            )
        if distribution or day in schedule:
            if shares > 0:
                if day not in schedule:
                    raise ValueError("held dividend lacks verified payment schedule")
                event = schedule[day]
                if abs(distribution - event["amount"]) > 0.001:
                    raise ValueError("dividend amount conflict")
                amount = shares * event["amount"]
                claims.append(
                    {"ex_date": day, "pay_date": event["pay_date"], "amount": amount, "paid": False}
                )
                cumulative_accrual += amount
                events.append(
                    {
                        "date": day,
                        "kind": "dividend_receivable",
                        "entitled_shares": shares,
                        "per_share": event["amount"],
                        "amount": amount,
                        "pay_date": event["pay_date"],
                    }
                )
            else:
                events.append(
                    {
                        "date": day,
                        "kind": "no_dividend_entitlement",
                        "entitled_shares": 0.0,
                        "amount": 0.0,
                    }
                )
        for claim in claims:
            if not claim["paid"] and claim["pay_date"] == day:
                cash += claim["amount"]
                claim["paid"] = True
                cumulative_paid += claim["amount"]
                events.append(
                    {
                        "date": day,
                        "kind": "dividend_cash_payment",
                        "amount": claim["amount"],
                        "ex_date": claim["ex_date"],
                    }
                )
        receivable = sum(c["amount"] for c in claims if not c["paid"])
        if weekly_targets is not None:
            nav_open = cash + receivable + shares * bar.Open
        if i in rebalances:
            signal = rebalances[i]
            delta = signal["target_fraction"] * nav_open / bar.Open - shares
            fill = bar.Open * (1 + slip if delta > 0 else 1 - slip)
            delta = min(delta, cash / (fill * (1 + fee)))
            if abs(delta) > 1e-10:
                commission = abs(delta) * fill * fee
                cash -= delta * fill + commission
                shares += delta
                trades.append(
                    dict(
                        date=day,
                        decision_date=signal["decision_date"],
                        side="BUY" if delta > 0 else "SELL",
                        execution="open",
                        shares=abs(delta),
                        fill_price=fill,
                        fee=commission,
                        cash_after=cash,
                        shares_after=shares,
                        target_fraction=signal["target_fraction"],
                    )
                )
        if i in entries and entries[i]["action"] == "BUY":
            desired = buy_fraction * (cash + receivable + shares * bar.Open) / bar.Open
            fill = bar.Open * (1 + slip)
            if "target_fraction" in entries[i]:
                # New explicit orders allocate an all-in NAV budget, including
                # entry fee/slippage. Legacy orders preserve existing sizing.
                desired = (
                    entries[i]["target_fraction"]
                    * (cash + receivable + shares * bar.Open)
                    / (fill * (1 + fee))
                )
            quantity = min(desired, cash / (fill * (1 + fee)))
            commission = quantity * fill * fee
            cash -= quantity * fill + commission
            shares += quantity
            trades.append(
                {
                    "date": day,
                    "sample_id": entries[i]["sample_id"],
                    "side": "BUY",
                    "execution": "open",
                    "shares": quantity,
                    "fill_price": fill,
                    "fee": commission,
                    "cash_after": cash,
                }
            )
        if i in exits and shares > 0:
            quantity = shares
            fill = bar.Close * (1 - slip)
            commission = quantity * fill * fee
            cash += quantity * fill - commission
            shares = 0.0
            trades.append(
                {
                    "date": day,
                    "sample_id": exits[i]["sample_id"],
                    "side": "SELL",
                    "execution": "close",
                    "shares": quantity,
                    "fill_price": fill,
                    "fee": commission,
                    "cash_after": cash,
                }
            )
        if cash < -1e-7 or shares < -1e-7:
            raise AssertionError("borrowing or shorting")
        nav = cash + shares * bar.Close + receivable
        peak = max(peak, nav)
        ledger.append(
            {
                "date": day,
                "cash": cash,
                "shares": shares,
                "receivable": receivable,
                "market_value": shares * bar.Close,
                "nav": nav,
                "daily_pnl": nav - previous,
                "drawdown": nav / peak - 1,
                "dividend_accrued": cumulative_accrual,
                "dividend_cash_received": cumulative_paid,
            }
        )
        if weekly_targets is not None:
            ledger[-1]["pretrade_open_nav"] = nav_open
        previous = nav
    trading_cashflow = sum(
        (1 if t["side"] == "SELL" else -1) * t["shares"] * t["fill_price"] - t["fee"]
        for t in trades
    )
    difference = cash - initial_cash - trading_cashflow - cumulative_paid
    if abs(difference) > 1e-6:
        raise AssertionError("cash identity failed")
    return {
        "ledger": ledger,
        "trades": trades,
        "corporate_events": events,
        "metrics": {
            "net_return": ledger[-1]["nav"] / initial_cash - 1,
            "maximum_daily_close_drawdown": min(r["drawdown"] for r in ledger),
            "dividend_accrued": cumulative_accrual,
            "dividend_cash_received": cumulative_paid,
            "unpaid_receivable": ledger[-1]["receivable"],
            "fees": sum(t["fee"] for t in trades),
            "entered_windows": sum(t["side"] == "BUY" for t in trades),
            "cash_identity_error": difference,
        },
    }
