"""Offline prospective adaptation of Trading-R1 §3.5, separate from trading P&L.

The paper's Algorithm S1 uses backward shift despite prose saying forward
returns. This implementation explicitly uses forward EMA returns as targets,
trailing return volatility at decision time, and train-only frozen quantiles.
It is a documented methodological adaptation, not an exact paper reproduction.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from quant_ai.provenance import write_json_atomic

LABEL_VERSION = "trading-r1-forward-v1"
HORIZONS = (3, 7, 15)
WEIGHTS = (0.3, 0.5, 0.2)
QUANTILES = (0.03, 0.15, 0.53, 0.85)
CLASSES = ("STRONG_SELL", "SELL", "HOLD", "BUY", "STRONG_BUY")


def build_labels(frame: pd.DataFrame, *, train_end: str, min_train: int = 60) -> dict:
    """Input columns: ticker, date, close; one row per observed trading session.

    Future target values live only in this output, never in compact evidence.
    All 15-session outcomes used to fit thresholds must finish by train_end.
    Tail and warm-up rows remain unlabelled. Quantiles are fitted per ticker.
    """
    required = {"ticker", "date", "close"}
    if not required.issubset(frame.columns):
        raise ValueError("CSV requires ticker, date, close columns")
    if min_train < 20:
        raise ValueError("min_train must be at least 20")
    frame = frame[list(sorted(required))].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["close"] = pd.to_numeric(frame["close"], errors="raise")
    if frame.empty or frame["ticker"].isna().any() or frame["date"].isna().any():
        raise ValueError("Missing ticker/date or empty price input")
    if not np.isfinite(frame["close"]).all() or (frame["close"] <= 0).any():
        raise ValueError("Close prices must be finite and positive")
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/session")
    boundary = pd.Timestamp(train_end)
    if boundary.tzinfo is not None or frame["date"].dt.tz is not None:
        raise ValueError("Use timezone-naive trading session dates")
    records, thresholds = [], {}
    for ticker, group in frame.groupby("ticker", sort=True):
        group = group.sort_values("date").reset_index(drop=True)
        prices, dates = group["close"], group["date"]
        ema = prices.ewm(span=3, adjust=True).mean()
        score = pd.Series(0.0, index=group.index)
        for horizon, weight in zip(HORIZONS, WEIGHTS, strict=True):
            trailing = ema / ema.shift(horizon) - 1
            volatility = trailing.rolling(20, min_periods=20).std(ddof=1)
            forward = ema.shift(-horizon) / ema - 1
            score += weight * forward / volatility.where(volatility > 1e-12)
        maturity = dates.shift(-max(HORIZONS))
        eligible = score.notna() & np.isfinite(score)
        fit = eligible & (maturity <= boundary)
        if fit.sum() < min_train:
            raise ValueError(
                f"{ticker}: only {fit.sum()} mature training targets; need {min_train}"
            )
        cuts = score[fit].quantile(QUANTILES).to_numpy()
        if not np.all(np.diff(cuts) > 0):
            raise ValueError(f"{ticker}: degenerate quantile thresholds")
        thresholds[str(ticker)] = {
            "values": cuts.tolist(),
            "training_count": int(fit.sum()),
            "last_training_decision": dates[fit].max().date().isoformat(),
            "last_training_label_end": maturity[fit].max().date().isoformat(),
        }
        for index in group.index:
            valid = bool(eligible[index])
            split = "train" if fit[index] else "test" if dates[index] > boundary else "purged"
            records.append(
                {
                    "ticker": str(ticker),
                    "decision_date": dates[index].date().isoformat(),
                    "label_end_date": maturity[index].date().isoformat()
                    if pd.notna(maturity[index])
                    else None,
                    "split": split,
                    "weighted_signal": float(score[index]) if valid else None,
                    "label": CLASSES[int(np.searchsorted(cuts, score[index], side="right"))]
                    if valid and split != "purged"
                    else None,
                }
            )
    return {
        "label_version": LABEL_VERSION,
        "train_end": boundary.date().isoformat(),
        "horizons": list(HORIZONS),
        "weights": list(WEIGHTS),
        "quantiles": list(QUANTILES),
        "thresholds_by_ticker": thresholds,
        "records": records,
        "notes": [
            "Forward EMA targets, not executable next-open returns or portfolio profits.",
            "EMA adjust=True; trailing 20-session horizon-return volatility, ddof=1.",
            "Thresholds frozen on targets fully observed by train_end; 15-session purge.",
            "Historical adjusted prices are not proof of point-in-time vendor snapshots.",
        ],
    }


def build_label_file(source: Path, output: Path, *, train_end: str) -> Path:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite labels: {output}")
    payload = source.read_bytes()
    result = build_labels(pd.read_csv(source), train_end=train_end)
    result["source_sha256"] = hashlib.sha256(payload).hexdigest()
    write_json_atomic(output, result)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-end", required=True)
    args = parser.parse_args()
    print(build_label_file(args.prices, args.output, train_end=args.train_end))


if __name__ == "__main__":
    main()
