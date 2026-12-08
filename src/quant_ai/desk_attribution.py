"""Seal comparable forward targets and attribute paper P&L to next-open decisions."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant_ai import portfolio
from quant_ai.cash_portfolio import simulate_cash
from quant_ai.desk_observations import (
    ISSUER_URL,
    distribution_schedule,
    missing_weeks,
    observed_bars,
    observed_distributions,
)
from quant_ai.desk_router_study import FEATURES, training_rows
from quant_ai.model_desk import (
    CAL,
    COSTS,
    VERSION,
    load_snapshot,
    model_targets,
    persist,
    shadow_session,
    signals,
)

ROOT = Path("artifacts/model_desk") / VERSION
STUDY = Path("artifacts/model_desk/router_study_v1/report.json")
CAPITAL = 10000


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, data):
    persist(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def seal(day):
    out = ROOT / "four_books" / f"{day}.json"
    if out.exists():
        return out
    raw = (ROOT / "shadow" / f"{day}.json").read_bytes()
    book = json.loads(raw)
    now = pd.Timestamp.now(tz="UTC")
    execution = shadow_session(day, now)
    if (
        book["decision_session"] != day
        or book["next_open"] != execution
        or not (CAL.session_close(day) <= pd.Timestamp(book["observed_at"]) <= now)
    ):
        raise ValueError("Invalid sealed decision clock")
    record = book["target_fractions_and_scores"]
    prices, source = load_snapshot()
    study = json.loads(STUDY.read_bytes())
    if source != study["snapshot"]:
        raise ValueError("Training input changed")
    train = training_rows(prices, model_targets(prices))
    fit = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(
        train[FEATURES], train.trend_won
    )
    check = pd.DataFrame(study["decisions"])
    np.testing.assert_allclose(
        fit.predict_proba(check[FEATURES])[:, 1], check.trend_win_probability, atol=1e-12, rtol=0
    )
    p = float(fit.predict_proba(pd.DataFrame([record])[FEATURES])[0, 1])
    weight = 0.6 if p > 0.5 else 0.4 if p < 0.5 else 0.5
    targets = dict(
        equal=record["equal"],
        constant_tilt=0.6 * record["trend"] + 0.4 * record["pullback"],
        router=weight * record["trend"] + (1 - weight) * record["pullback"],
        # ADR 0065: the GLM arm matched this deterministic rule on 95% of holdout weeks.
        adaptive=record["adaptive"],
    )
    if not all(0 <= t <= 0.5 for t in targets.values()):
        raise ValueError("Unpermitted exposure")
    finished = pd.Timestamp.now(tz="UTC")
    shadow_session(day, finished)
    save(
        out,
        dict(
            decision_date=day,
            sealed_at=finished.isoformat(),
            next_open=execution,
            trend=record["trend"],
            pullback=record["pullback"],
            targets=targets,
            router_trend_weight=weight,
            router_p_trend_wins=p,
            study_hash=digest(STUDY.read_bytes()),
            shadow_hash=digest(raw),
        ),
    )
    return out


def attribute(prices, targets, methods, *, dividends=None):
    """Partition gross holding P&L and all trade costs at pre-trade opening NAV."""
    prices = prices.reset_index(drop=True)
    opens = prices.set_index("Date").Open
    days = prices.Date.tolist()
    records = []
    summary = {}
    for name in methods:
        if dividends is None:
            book = portfolio.simulate(prices, signals(targets[name]), initial_cash=CAPITAL, **COSTS)
        else:
            book = simulate_cash(
                prices,
                [],
                dividends,
                weekly_targets=signals(targets[name]),
                initial_cash=CAPITAL,
                **COSTS,
            )
        ledger = pd.DataFrame(book["ledger"]).set_index("date")
        trades = {t["decision_date"]: t for t in book["trades"]}
        starts = [days.index(day) + 1 for day in targets.index]

        def nav_before(i, ledger=ledger):
            if i >= len(days):
                return ledger.nav.iloc[-1]
            if "pretrade_open_nav" in ledger:
                return ledger.pretrade_open_nav.iloc[i]
            previous = ledger.iloc[i - 1]
            return previous.cash + previous.shares * opens.iloc[i]

        for k, (day, start) in enumerate(zip(targets.index, starts, strict=True)):
            end = starts[k + 1] if k + 1 < len(starts) else len(days)
            trade = trades.get(day)
            fee = trade["fee"] if trade else 0.0
            slip = abs(trade["fill_price"] - opens.iloc[start]) * trade["shares"] if trade else 0.0
            records.append(
                dict(
                    method=name,
                    decision_date=day,
                    target=float(targets.at[day, name]),
                    disagreement=bool(targets.at[day, "trend"] != targets.at[day, "pullback"]),
                    entry=days[start] if start < len(days) else None,
                    mark_at=days[end] if end < len(days) else days[-1],
                    status="pending"
                    if start == len(days)
                    else ("closed_window" if end < len(days) else "marked_to_close"),
                    trade=trade,
                    fee=fee,
                    slippage=slip,
                    signed_shares=(trade["shares"] * (1 if trade["side"] == "BUY" else -1))
                    if trade
                    else 0.0,
                    net_pnl=float(nav_before(end) - nav_before(start)),
                )
            )
        summary[name] = dict(**book["metrics"])
        if dividends is not None:
            summary[name].update(
                daily_ledger=book["ledger"],
                corporate_events=book["corporate_events"],
                trade_count=len(book["trades"]),
            )
    rows = pd.DataFrame(records)
    for name in methods:
        a = rows[rows.method == name].set_index("decision_date")
        peers = {}
        for control in ("equal", "constant_tilt"):
            b = rows[rows.method == control].set_index("decision_date")
            delta = a.net_pnl - b.net_pnl
            for index, value in delta.items():
                row = records[a.index.get_loc(index) + list(methods).index(name) * len(targets)]
                row.setdefault("versus", {})[control] = dict(
                    net_pnl=value,
                    delta_signed_shares=float(
                        a.at[index, "signed_shares"] - b.at[index, "signed_shares"]
                    ),
                    delta_cost=float(
                        a.at[index, "fee"]
                        + a.at[index, "slippage"]
                        - b.at[index, "fee"]
                        - b.at[index, "slippage"]
                    ),
                )
            diff = (a.target - b.target).abs() > 1e-10
            filled = a.entry.notna()
            peers[control] = dict(
                changed_target_executed=int((diff & filled).sum()),
                net_pnl=float(delta.sum()),
                disagreement_net_pnl=float(delta[a.disagreement].sum()),
                agreement_net_pnl=float(delta[~a.disagreement].sum()),
            )
        summary[name]["versus"] = peers
        if not np.isclose(
            a.net_pnl.sum(), summary[name]["net_return"] * CAPITAL, atol=1e-7, rtol=0
        ):
            raise ValueError("Weekly attribution does not reconcile to full ledger")
    return dict(initial_cash=CAPITAL, methods=summary, weekly=records)


# ADR 0065: the fourth book continues as adaptive. Its only GLM seal (2026-12-04) equals
# the adaptive target, which forward scoring checks against the sealed shadow receipt.
RENAMED = {"glm": "adaptive"}
FORWARD_METHODS = ["equal", "constant_tilt", "router", "adaptive"]


def sealed_targets(s):
    targets = dict(s["targets"])
    if "glm" in targets:
        shadow = json.loads((ROOT / "shadow" / f"{s['decision_date']}.json").read_bytes())
        if targets["glm"] != shadow["target_fractions_and_scores"]["adaptive"]:
            raise ValueError("GLM seal differs from adaptive; the book cannot be continued")
        targets["adaptive"] = targets.pop("glm")
    return targets


def verify_posted_ledgers(result, prior):
    """A data revision must not rewrite a previously posted fill or cash balance."""
    for name, book in prior["methods"].items():
        posted = book["daily_ledger"]
        current = result["methods"][RENAMED.get(name, name)]["daily_ledger"][: len(posted)]
        if posted != current:
            raise ValueError(f"Previously posted {name} balances changed through {prior['as_of']}")
    for name, fingerprint in prior["decision_hashes"].items():
        if result["decision_hashes"].get(name) != fingerprint:
            raise ValueError(f"Previously scored decision changed: {name}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["history", "seal", "forward"])
    cli.add_argument("--date")
    cli.add_argument("--bars", type=Path)
    cli.add_argument(
        "--issuer-xlsx", type=Path, help="Saved US issuer distribution workbook for offline scoring"
    )
    args = cli.parse_args()
    if args.mode == "seal":
        if not args.date:
            cli.error("--date required")
        print(seal(args.date))
        return
    if args.mode == "history":
        prices, source = load_snapshot()
        study = json.loads(STUDY.read_text())
        if source != study["snapshot"]:
            raise ValueError("Historical snapshot mismatch")
        targets = pd.DataFrame(study["decisions"]).set_index("decision_date")
        result = attribute(
            prices[prices.Date >= "2024-01-01"],
            targets,
            ["equal", "constant_tilt", "adaptive", "router"],
        )
        for name, metrics in result["methods"].items():
            np.testing.assert_allclose(
                metrics["net_return"], study["methods"][name]["net_return"], rtol=0, atol=1e-12
            )
        result["source"] = source
        out = STUDY.parent / "weekly_attribution.json"
    else:
        files = sorted((ROOT / "four_books").glob("*.json"))
        if not files:
            cli.error("No sealed four-book decisions")
        now = pd.Timestamp.now(tz="UTC")
        raw = args.bars.read_bytes() if args.bars else observed_bars(now)
        input_path = ROOT / "observations" / (digest(raw) + ".csv")
        load_snapshot(input_path, payload=raw)
        persist(input_path, raw)
        bars = pd.read_csv(io.BytesIO(raw))
        sealed = [json.loads(f.read_text()) for f in files]
        last = bars.Date.iloc[-1]
        if CAL.session_close(last) > pd.Timestamp.now(tz="UTC"):
            raise ValueError("Daily bar still open")
        if last < sealed[-1]["decision_date"]:
            raise ValueError("Snapshot predates sealed decisions")
        frame = bars[bars.Date >= sealed[0]["decision_date"]]
        if frame[["Stock Splits", "Capital Gains"]].ne(0).any().any():
            raise ValueError("Split or capital gain requires separate reconciliation")
        targets = pd.DataFrame(
            [
                dict(
                    decision_date=s["decision_date"],
                    trend=s["trend"],
                    pullback=s["pullback"],
                    **sealed_targets(s),
                )
                for s in sealed
            ]
        ).set_index("decision_date")
        issuer = args.issuer_xlsx.read_bytes() if args.issuer_xlsx else observed_distributions()
        issuer_path = ROOT / "observations" / (digest(issuer) + ".xlsx")
        persist(issuer_path, issuer)
        schedule = distribution_schedule(issuer, frame)
        result = attribute(frame, targets, FORWARD_METHODS, dividends=schedule)
        for f, s in zip(files, sealed, strict=True):
            day = s["decision_date"]
            if f.stem != day or shadow_session(day, pd.Timestamp(s["sealed_at"])) != s["next_open"]:
                raise ValueError("Invalid sealed execution clock")
            for folder in ("shadow", "glm"):
                if (
                    folder + "_hash" in s
                    and digest((ROOT / folder / f.name).read_bytes()) != s[folder + "_hash"]
                ):
                    raise ValueError("Sealed source receipt changed")
        result.update(
            missing_decision_weeks=missing_weeks(frame.Date.iloc[0], last, targets.index, now),
            price_path=str(input_path),
            issuer_path=str(issuer_path),
            issuer_url=ISSUER_URL,
            verified_distributions=schedule,
        )
        result.update(
            price_sha256=digest(raw),
            as_of=last,
            paper=True,
            broker_orders=0,
            decision_hashes={f.name: digest(f.read_bytes()) for f in files},
        )
        score_dir = ROOT / "forward_cash_v2"
        earlier = sorted(p for p in score_dir.glob("*.json") if p.name[:10] <= last)
        if earlier:
            verify_posted_ledgers(result, json.loads(earlier[-1].read_text()))
        out = (
            ROOT
            / "forward_cash_v2"
            / f"{last}-{digest(json.dumps(result, sort_keys=True).encode())[:16]}.json"
        )
    save(out, result)
    print(out)
    for name, m in result["methods"].items():
        print(name, m["versus"]["equal"])


if __name__ == "__main__":
    main()
