"""Offline, single-asset long-only daily accounting. No inference or downloads."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

VERSION = "daily-long-only-v2"


def workflow_signals(pairs, *, ticker, provider, protocol):
    """Explicit (workflow, compact) selection; never silently mix model cohorts."""
    signals, provenance, models = [], [], set()
    for workflow_path, compact_path in pairs:
        raw, evidence = Path(workflow_path).read_bytes(), Path(compact_path).read_bytes()
        workflow, compact = json.loads(raw), json.loads(evidence)
        if (
            workflow.get("status") != "succeeded"
            or workflow.get("provider", "gemini") != provider
            or workflow.get("protocol_version") != protocol
            or compact["ticker"] != ticker
            or workflow.get("compact_sha256") != hashlib.sha256(evidence).hexdigest()
        ):
            raise ValueError("workflow cohort or evidence hash mismatch")
        stamp = pd.Timestamp(compact["decision_time"])
        if stamp.tzinfo is None:
            raise ValueError("decision timestamp must include timezone")
        decision = workflow["decision"]
        if decision["horizon_trading_days"] != 7:
            raise ValueError("only fixed 7-day prediction cohort accepted")
        signals.append(
            {
                "decision_date": stamp.tz_convert("America/New_York").date().isoformat(),
                "action": decision["action"],
            }
        )
        models.add(workflow["model"])
        provenance.append(
            {
                "workflow_path": str(workflow_path),
                "compact_path": str(compact_path),
                "workflow_sha256": hashlib.sha256(raw).hexdigest(),
                "compact_sha256": hashlib.sha256(evidence).hexdigest(),
            }
        )
    if len(models) != 1 or len({s["decision_date"] for s in signals}) != len(signals):
        raise ValueError("select one model and one prediction per date")
    return sorted(signals, key=lambda s: s["decision_date"]), provenance


def simulate(
    prices,
    signals,
    *,
    initial_cash=10000.0,
    buy_fraction=0.5,
    fee_bps=5.0,
    slippage_bps=0.0,
    holding_mode="continuous",
):
    """Signals at session close execute next supplied session open.

    TARGET rebalances to an explicit long-only fraction.
    BUY targets a fixed fraction of pre-trade NAV, SELL liquidates, HOLD preserves
    shares. Repeated BUY rebalances (not another allocation). Fractional shares;
    continuous mode has no expiry; fixed_7d reserves nonoverlapping seven-session
    windows for every action and liquidates at day-seven close. Incomplete windows
    are not entered. No borrowing, shorts, dividends or arbitrary terminal exit.
    Prices must be a complete, consistent adjusted OHLC session snapshot.
    """
    if holding_mode not in {"continuous", "fixed_7d"}:
        raise ValueError("unknown holding_mode")
    for value in (initial_cash, buy_fraction, fee_bps, slippage_bps):
        if not math.isfinite(value):
            raise ValueError("nonfinite configuration")
    if (
        initial_cash <= 0
        or not 0 <= buy_fraction <= 1
        or not 0 <= fee_bps < 10000
        or not 0 <= slippage_bps < 10000
    ):
        raise ValueError("invalid cash, fraction, fee or slippage")
    frame = prices.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    if (
        frame.empty
        or frame.Date.dt.tz is not None
        or not (frame.Date == frame.Date.dt.normalize()).all()
    ):
        raise ValueError("require nonempty timezone-naive session dates")
    if frame.Date.duplicated().any() or not frame.Date.is_monotonic_increasing:
        raise ValueError("sessions must be unique and sorted")
    for field in ("Open", "High", "Low", "Close"):
        if not frame[field].map(lambda v: math.isfinite(v) and v > 0).all():
            raise ValueError("invalid OHLC")
    if (
        (frame.High < frame[["Open", "Close", "Low"]].max(axis=1))
        | (frame.Low > frame[["Open", "Close", "High"]].min(axis=1))
    ).any():
        raise ValueError("inconsistent OHLC")
    dates = frame.Date.dt.strftime("%Y-%m-%d").tolist()
    scheduled, pending, seen = {}, [], set()
    for signal in signals:
        date, action = signal["decision_date"], signal["action"]
        if date in seen:
            raise ValueError("duplicate decision date; select one prediction per session")
        seen.add(date)
        if date not in dates or action not in {"BUY", "HOLD", "SELL", "TARGET"}:
            raise ValueError("invalid action or decision session")
        if action == "TARGET":
            fraction = signal.get("target_fraction")
            if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
                raise ValueError("TARGET requires a long-only target_fraction")
        index = dates.index(date) + 1
        if index == len(dates):
            pending.append(signal)
        else:
            scheduled[index] = signal
    windows, skipped = [], []
    expiries = {}
    if holding_mode == "fixed_7d":
        filtered, last_exit = {}, -1
        for entry, signal in sorted(scheduled.items()):
            if entry <= last_exit:
                skipped.append({**signal, "reason": "overlapping_window"})
                continue
            end = entry + 6  # Entry session is day 1; day 7 exits at close.
            if end >= len(dates):
                pending.append({**signal, "reason": "incomplete_7_session_window"})
                continue
            filtered[entry] = signal
            expiries[end] = signal
            windows.append(
                {
                    "decision_date": signal["decision_date"],
                    "entry_date": dates[entry],
                    "exit_date": dates[end],
                }
            )
            last_exit = end
        scheduled = filtered
    cash, shares, peak = float(initial_cash), 0.0, float(initial_cash)
    previous_nav = float(initial_cash)
    ledger, trades = [], []
    fee, slip = fee_bps / 10000, slippage_bps / 10000
    for index, row in enumerate(frame.itertuples(index=False)):
        signal = scheduled.get(index)
        nav_open = cash + shares * row.Open
        if signal and signal["action"] != "HOLD":
            target = buy_fraction if signal["action"] == "BUY" else 0.0
            if signal["action"] == "TARGET":
                target = signal["target_fraction"]
            desired = target * nav_open / row.Open
            delta = desired - shares
            fill = row.Open * (1 + slip if delta > 0 else 1 - slip)
            if delta > 0:
                delta = min(delta, cash / (fill * (1 + fee)))
            if abs(delta) > 1e-10:
                commission = abs(delta) * fill * fee
                cash -= delta * fill + commission
                shares += delta
                trades.append(
                    {
                        "date": dates[index],
                        "decision_date": signal["decision_date"],
                        "side": "BUY" if delta > 0 else "SELL",
                        "execution": "open",
                        "operation": "increase"
                        if delta > 0
                        else ("liquidate" if target == 0 else "reduce"),
                        "shares": abs(delta),
                        "fill_price": fill,
                        "fee": commission,
                        "target_fraction": target,
                        "cash_after": cash,
                        "shares_after": shares,
                    }
                )
        if index in expiries and shares > 0:
            fill = row.Close * (1 - slip)
            commission = shares * fill * fee
            quantity = shares
            cash += quantity * fill - commission
            shares = 0.0
            trades.append(
                {
                    "date": dates[index],
                    "decision_date": expiries[index]["decision_date"],
                    "side": "SELL",
                    "execution": "close",
                    "operation": "expiry",
                    "shares": quantity,
                    "fill_price": fill,
                    "fee": commission,
                    "target_fraction": 0.0,
                    "cash_after": cash,
                    "shares_after": 0.0,
                }
            )
        if cash < -1e-7 or shares < -1e-7:
            raise AssertionError("long-only accounting violated")
        nav = cash + shares * row.Close
        peak = max(peak, nav)
        ledger.append(
            {
                "date": dates[index],
                "action": signal["action"] if signal else None,
                "cash": cash,
                "shares": shares,
                "market_value": shares * row.Close,
                "nav": nav,
                "drawdown": nav / peak - 1,
                "daily_pnl": nav - previous_nav,
                "daily_return": nav / previous_nav - 1,
            }
        )
        previous_nav = nav
    return {
        "version": VERSION,
        "config": {
            "initial_cash": initial_cash,
            "buy_fraction": buy_fraction,
            "fee_bps": fee_bps,
            "slippage_bps": slippage_bps,
            "holding_mode": holding_mode,
        },
        "ledger": ledger,
        "trades": trades,
        "pending_signals": pending,
        "skipped_signals": skipped,
        "windows": windows,
        "metrics": {
            "net_return": ledger[-1]["nav"] / initial_cash - 1,
            "maximum_daily_close_drawdown": min(r["drawdown"] for r in ledger),
            "fees": sum(r["fee"] for r in trades),
            "trade_count": len(trades),
        },
        "limitations": "Single asset; fractional adjusted-price units, "
        "not broker share instructions. "
        "No arbitrary terminal exit, separate dividend cash flows, interest, taxes, "
        "shorts or intraday drawdown. Complete-window selection depends on snapshot end.",
    }


def compare(prices, signals, **kwargs):
    """All strategies share the same dates, costs, execution and initial capital."""
    by_date = prices.set_index("Date").copy()
    by_date.index = pd.to_datetime(by_date.index).strftime("%Y-%m-%d")
    close = by_date.Close
    momentum = close.pct_change(20)
    sma = close.rolling(50).mean()

    def baseline(series):
        return [
            {
                "decision_date": s["decision_date"],
                "action": "HOLD"
                if pd.isna(series.loc[s["decision_date"]])
                else ("BUY" if series.loc[s["decision_date"]] > 0 else "SELL"),
            }
            for s in signals
        ]

    results = {
        "predictions": simulate(prices, signals, **kwargs),
        "cash": simulate(prices, [{**s, "action": "HOLD"} for s in signals], **kwargs),
        "momentum_20d": simulate(prices, baseline(momentum), **kwargs),
        "sma50": simulate(prices, baseline(close / sma - 1), **kwargs),
    }
    # Continuous fixed-fraction entry, no periodic rebalancing.
    first = sorted(signals, key=lambda s: s["decision_date"])[0] if signals else None
    if kwargs.get("holding_mode") == "fixed_7d":
        results["always_buy_7d"] = simulate(
            prices, [{**s, "action": "BUY"} for s in signals], **kwargs
        )
    else:
        results["buy_and_hold"] = simulate(
            prices, [{**first, "action": "BUY"}] if first else [], **kwargs
        )
    return results


def save_comparison(price_path: Path, signal_path: Path, output: Path, **kwargs):
    """Exclusive new directory with copied inputs, hashes and ledgers; originals untouched."""
    price_bytes, signal_bytes = price_path.read_bytes(), signal_path.read_bytes()
    import io

    results = compare(pd.read_csv(io.BytesIO(price_bytes)), json.loads(signal_bytes), **kwargs)
    output.mkdir(parents=True, exist_ok=False)
    (output / "prices.csv").write_bytes(price_bytes)
    (output / "signals.json").write_bytes(signal_bytes)
    for name, result in results.items():
        pd.DataFrame(result["ledger"]).to_csv(output / f"{name}_daily.csv", index=False)
        pd.DataFrame(result["trades"]).to_csv(output / f"{name}_trades.csv", index=False)
    report = {
        "version": VERSION,
        "input_hashes": {
            "prices": hashlib.sha256(price_bytes).hexdigest(),
            "signals": hashlib.sha256(signal_bytes).hexdigest(),
        },
        "engine_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results": results,
        "predictive_edge_established": False,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
