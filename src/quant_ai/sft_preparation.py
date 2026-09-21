"""Prepare extended immutable price labels for the decision-only SFT baseline."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from quant_ai.market_evidence import download_market_snapshot
from quant_ai.provenance import write_json_atomic
from quant_ai.trading_r1_labels import build_label_file

SFT_TICKERS = ("AAPL", "MSFT", "NVDA")
SPY_EXCLUSION = "ETF-specific historical holdings/NAV profile is not implemented for SFT v1"


def prepare_sft_labels(
    *,
    storage: Path,
    start: date = date(2023, 1, 1),
    end_exclusive: date = date(2025, 6, 2),
    train_end: date = date(2024, 10, 30),
) -> Path:
    if end_exclusive < date(2025, 6, 1):
        raise ValueError("Label price range must extend through at least 2025-06-01")
    frames = []
    snapshot_hashes = {}
    for ticker in SFT_TICKERS:
        frame, metadata = download_market_snapshot(
            ticker, start=start, end=end_exclusive, storage=storage
        )
        dates = pd.to_datetime(frame["Date"], errors="raise")
        closes = pd.to_numeric(frame["Close"], errors="raise")
        frames.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "date": dates.dt.strftime("%Y-%m-%d"),
                    "close": closes.to_numpy(),
                }
            )
        )
        snapshot_hashes[ticker] = metadata["payload_sha256"]
    prices = pd.concat(frames, ignore_index=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = storage / "artifacts" / "labels" / f"sft_v1_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    price_path = output / "prices.csv"
    prices.to_csv(price_path, index=False)
    write_json_atomic(
        output / "source.json",
        {
            "source": "Yahoo Finance via yfinance; adjusted OHLCV prototype",
            "start": start.isoformat(),
            "end_exclusive": end_exclusive.isoformat(),
            "train_end": train_end.isoformat(),
            "tickers": list(SFT_TICKERS),
            "excluded": {"SPY": SPY_EXCLUSION},
            "snapshot_sha256_by_ticker": snapshot_hashes,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "purpose": "decision-only SFT label construction; no performance claim",
        },
    )
    return build_label_file(
        price_path, output / "labels.json", train_end=train_end.isoformat()
    )
