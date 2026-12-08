"""Offline replay of the registered GLM allocation policy on historical packets (ADR 0065).

The forward GLM arm sees only four numbers per week (two target fractions and two
63-session net returns), with no date. That makes the policy a function of the packet,
so it can be queried on every historical packet and replayed under the same
execution and cost model instead of waiting for one forward observation per week.

    python -B -m quant_ai.desk_glm_policy plan      # count calls, no network
    python -B -m quant_ai.desk_glm_policy collect   # needs COURSE_API_KEY; resumable
    python -B -m quant_ai.desk_glm_policy evaluate  # offline report

Periods: holdout_1994_2017 (primary, untouched by any prior study), pre_2024 and
from_2024 (both on the registered catalog snapshot; neither is a clean holdout).
"""

import argparse
import fcntl
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quant_ai import portfolio
from quant_ai.course_glm import COURSE_MODEL, CourseProxyError
from quant_ai.desk_manager import PACKET_KEYS, Proposal, allocation_prompt
from quant_ai.model_desk import COSTS, load_snapshot, model_targets, persist, signals

POLICY = "glm-allocation-v1"
ROOT = Path("artifacts/model_desk/glm_policy_v1")
STORE = ROOT / "responses.jsonl"
BOUNDARY = "2024-01-01"
HOLDOUT_END = "2018-01-01"
# Never used by any study before ADR 0065: content-addressed SPY bars 1993-01-29..2018-12-31.
HOLDOUT = ROOT / "inputs/c459289fefc2da99d0693b3822481b90cf180ccb3cf934fc3362d91e7ff7a667.csv"
BLOCK = 8


def packet(row):
    return {k: float(row[k]) for k in PACKET_KEYS}


def prompt_key(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def load_store(path=STORE):
    """Latest response per prompt hash. Append-only file; later lines never replace earlier."""
    store = {}
    if path.exists():
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            store.setdefault(entry["prompt_sha256"], entry)
    return store


def disagreements(targets):
    return targets.loc[targets.trend.ne(targets.pullback)]


def collect(targets, generate, *, path=STORE, limit=None, clock=lambda: datetime.now(timezone.utc)):
    """Query each distinct disagreement packet once. The decision date is never sent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with (path.parent / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = load_store(path)
        for day, row in disagreements(targets).iterrows():
            if limit is not None and done >= limit:
                break
            prompt = allocation_prompt(packet(row))
            key = prompt_key(prompt)
            if key in store:
                continue
            entry = dict(
                prompt_sha256=key,
                packet=packet(row),
                first_decision_session=str(day),
                model=COURSE_MODEL,
                policy=POLICY,
                started=clock().isoformat(),
            )
            try:
                entry.update(status="proposed", proposal=generate(prompt).model_dump())
            except CourseProxyError:
                raise  # Transport failure: halt so a later run retries the same packet.
            except (RuntimeError, ValueError, TimeoutError) as exc:
                entry.update(status="error_fallback", error_type=type(exc).__name__)
            entry["finished"] = clock().isoformat()
            with path.open("a") as stream:
                stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            store[key] = entry
            done += 1
    return done


def glm_weights(targets, store):
    """Trend weight per week. Agreement weeks are weight-invariant; errors use equal weights."""
    weights, status = [], []
    for _, row in targets.iterrows():
        if row.trend == row.pullback:
            weights.append(0.5)
            status.append("agreement")
            continue
        entry = store.get(prompt_key(allocation_prompt(packet(row))))
        if entry is None:
            raise ValueError("Missing GLM response; run collect first")
        if entry["status"] == "proposed":
            weights.append(Proposal(**entry["proposal"]).trend_weight_pct / 100)
        else:
            weights.append(0.5)
        status.append(entry["status"])
    return pd.Series(weights, index=targets.index), pd.Series(status, index=targets.index)


def next_interval_returns(prices, targets):
    """Gross return from the open after each decision to the open after the next decision."""
    opens = prices.set_index("Date").Open
    entry = opens.shift(-1).reindex(targets.index)
    return entry.shift(-1) / entry - 1


def exposure_split(delta, returns):
    """Split sum(delta * r) exactly into static extra exposure and timing (covariance).

    static = n * mean(delta) * mean(r): what holding the average exposure gap all period earns.
    timing = sum((delta - mean delta)(r - mean r)): value from *when* exposure differed.
    Only timing is evidence of allocation skill; static is beta that cash or SPY can buy.
    """
    d = np.asarray(delta, dtype=float)
    r = np.asarray(returns, dtype=float)
    n = len(d)
    if n == 0:
        return dict(n=0, total=0.0, static=0.0, timing=0.0)
    static = n * d.mean() * r.mean()
    return dict(
        n=n, total=float((d * r).sum()), static=float(static), timing=float((d * r).sum() - static)
    )


def timing_interval(delta, returns, *, draws=5000, seed=42):
    """Circular 8-week block bootstrap of mean weekly timing, annualized percentage points."""
    d = np.asarray(delta, dtype=float)
    r = np.asarray(returns, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(draws, (n + BLOCK - 1) // BLOCK))
    idx = ((starts[..., None] + np.arange(BLOCK)) % n).reshape(draws, -1)[:, :n]
    dd, rr = d[idx], r[idx]
    cov = ((dd - dd.mean(1, keepdims=True)) * (rr - rr.mean(1, keepdims=True))).mean(1)
    return (np.quantile(cov, [0.025, 0.975]) * 5200).tolist()


def fit_router(prices, targets):
    """The registered numerical router from desk_router_study: trained on 2019-2023 labels."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from quant_ai.desk_router_study import FEATURES, training_rows

    train = training_rows(prices, targets)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
    return model.fit(train[FEATURES], train.trend_won)


def router_weights(model, targets):
    from quant_ai.desk_router_study import FEATURES

    p = model.predict_proba(targets[FEATURES])[:, 1]
    return pd.Series(np.where(p > 0.5, 0.6, np.where(p < 0.5, 0.4, 0.5)), index=targets.index)


def datasets(holdout=HOLDOUT):
    """(prices, all targets, period targets) per period. Holdout targets stop before 2018."""
    prices, source = load_snapshot()
    targets = model_targets(prices)
    hold_prices, hold_source = load_snapshot(holdout, first="1993-01-29")
    if hold_source["sha256"] != holdout.stem:
        raise ValueError("Holdout snapshot hash mismatch")
    hold = model_targets(hold_prices)
    periods = {
        "holdout_1994_2017": (hold_prices, hold, hold.loc[hold.index < HOLDOUT_END]),
        "pre_2024": (prices, targets, targets.loc[targets.index < BOUNDARY]),
        "from_2024": (prices, targets, targets.loc[targets.index >= BOUNDARY]),
    }
    return periods, dict(catalog=source, holdout=hold_source)


def score_period(prices, full, part, store, router):
    weight, status = glm_weights(part, store)
    t = part.copy()
    t["glm_weight"] = weight
    t["glm"] = weight * t.trend + (1 - weight) * t.pullback
    t["constant_tilt"] = 0.6 * t.trend + 0.4 * t.pullback
    t["router_weight"] = router_weights(router, part)
    t["router"] = t.router_weight * t.trend + (1 - t.router_weight) * t.pullback
    t["r_next"] = next_interval_returns(prices, full).reindex(t.index)
    dis = t.trend.ne(t.pullback)
    later = full.index[full.index > t.index[-1]]
    frame = prices.loc[prices.Date >= t.index[0]]
    if len(later):
        frame = frame.loc[frame.Date <= later[0]]
    books = {}
    for m in ["equal", "adaptive", "constant_tilt", "router", "glm", "fixed50"]:
        run = portfolio.simulate(frame, signals(t[m]), **COSTS)
        ledger = pd.DataFrame(run["ledger"])
        books[m] = dict(
            **run["metrics"], mean_exposure=float((ledger.market_value / ledger.nav).mean())
        )
    scored = t.loc[t.r_next.notna()]
    paired = {}
    for c in ["equal", "adaptive", "constant_tilt", "router"]:
        delta = scored.glm - scored[c]
        split = exposure_split(delta, scored.r_next)
        paired[c] = dict(
            **{k: (v * 100 if k != "n" else v) for k, v in split.items()},
            units="sum of weekly NAV-fraction returns, percentage points",
            weeks_differing=int(delta.ne(0).sum()),
            mean_exposure_gap_pp=float(delta.mean() * 100),
            timing_annual_pp_ci95=timing_interval(delta, scored.r_next),
        )
    summary = dict(
        start=str(t.index[0]),
        end=str(frame.Date.iloc[-1]),
        decisions=len(t),
        disagreements=int(dis.sum()),
        status_counts=status[dis].value_counts().to_dict(),
        glm_weight_counts={str(k): int(v) for k, v in t.glm_weight[dis].value_counts().items()},
        agreement_with_adaptive=float(t.glm_weight[dis].eq(t.trend_weight[dis]).mean()),
        books=books,
        glm_minus=paired,
    )
    decisions = (
        t.assign(glm_status=status)
        .rename_axis("decision_date")
        .reset_index()
        .replace({np.nan: None})
        .to_dict("records")
    )
    return summary, decisions


def evaluate(periods, store):
    prices, targets = periods["pre_2024"][:2]
    router = fit_router(prices, targets)
    report = dict(
        policy=POLICY,
        model=COURSE_MODEL,
        primary="holdout_1994_2017",
        caveats=[
            "Packets carry no dates, but GLM pretraining may include this SPY history.",
            "Weekly paired splits use gross adjusted open-to-open returns; books charge costs.",
            "Router trains on 2019-2023 labels: in-sample for pre_2024, out-of-sample elsewhere.",
            "pre_2024 and from_2024 informed earlier research; only the holdout is clean.",
        ],
        periods={},
        decisions={},
    )
    for name, (p, full, part) in periods.items():
        report["periods"][name], report["decisions"][name] = score_period(
            p, full, part, store, router
        )
    return report


def all_packets(periods):
    """Holdout first, since it is the primary test."""
    return pd.concat([part for _, _, part in periods.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "collect", "evaluate"])
    parser.add_argument("--limit", type=int, help="Most new GLM calls in this run")
    args = parser.parse_args()
    periods, sources = datasets()
    store = load_store()
    if args.mode == "plan":
        plan = {}
        for name, (_, _, part) in periods.items():
            keys = {
                prompt_key(allocation_prompt(packet(r))) for _, r in disagreements(part).iterrows()
            }
            plan[name] = dict(
                weeks=len(part), distinct_prompts=len(keys), collected=len(keys & store.keys())
            )
        print(json.dumps(dict(snapshots=sources, periods=plan), indent=2))
        return
    if args.mode == "collect":
        from quant_ai.course_glm import course_generator, resolve_course_key

        key = resolve_course_key()
        if not key:
            raise SystemExit("Set COURSE_API_KEY or the course config in ~/.claude/settings.json")
        generator = course_generator(key)
        packets = all_packets(periods)
        n = collect(packets, lambda p: generator("model allocator", p, Proposal), limit=args.limit)
        keys = {
            prompt_key(allocation_prompt(packet(r))) for _, r in disagreements(packets).iterrows()
        }
        print(f"collected {n}; total {len(keys & load_store().keys())}/{len(keys)}")
        return
    report = evaluate(periods, store)
    report.update(
        snapshots=sources,
        responses_sha256=hashlib.sha256(STORE.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    raw = (json.dumps(report, indent=2, allow_nan=False, default=str) + "\n").encode()
    out = ROOT / f"report-{hashlib.sha256(raw).hexdigest()[:16]}.json"
    persist(out, raw)
    print(json.dumps({k: v for k, v in report.items() if k != "decisions"}, indent=2, default=str))
    print(out)


if __name__ == "__main__":
    main()
