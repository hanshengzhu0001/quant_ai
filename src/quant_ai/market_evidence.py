"""Add TradingAgents-compatible OHLCV and technical indicators to a bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from quant_ai.evidence_builder import EvidenceBundle, EvidenceRecord
from quant_ai.provenance import write_json_atomic

INDICATORS = (
    "close_10_ema",
    "close_50_sma",
    "close_200_sma",
    "macd",
    "macds",
    "macdh",
    "rsi",
    "boll",
    "boll_ub",
    "boll_lb",
    "atr",
    "vwma",
)


def calculate_market_records(frame, bundle: EvidenceBundle, metadata: dict[str, str]):
    """Calculate the same indicator vocabulary used by TradingAgents v0.3.1."""
    import pandas as pd
    from stockstats import wrap

    df = frame.copy()
    if "Date" not in df.columns:
        df = df.reset_index()
    parsed_dates = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df["Date"] = parsed_dates.dt.tz_convert(None)
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date")
    cutoff_date = pd.Timestamp(bundle.decision_time.date())
    df = df[df["Date"] <= cutoff_date]
    if len(df) < 200:
        raise ValueError("at least 200 pre-cutoff trading rows are required")
    latest = df.iloc[-1]
    if (cutoff_date - latest["Date"]).days > 10:
        raise ValueError("latest market row is stale relative to decision_time")

    stock = wrap(df.copy())
    for indicator in INDICATORS:
        stock[indicator]
    latest_stock = stock.iloc[-1]
    ticker = bundle.ticker
    latest_date = latest["Date"].date()
    cutoff_tz = bundle.decision_time.tzinfo
    fetched_at = datetime.fromisoformat(metadata["fetched_at"])

    def make_record(metric: str, value: float, unit: str, event_date=latest_date):
        event_time = datetime.combine(event_date, time(16), tzinfo=cutoff_tz)
        available_at = min(event_time, bundle.decision_time)
        return EvidenceRecord(
            evidence_id=f"market.{ticker}.{event_date}.{metric}",
            entity_id=ticker,
            modality="market",
            fact=f"{ticker} {metric} was {value} on {event_date}",
            event_time=event_time,
            published_at=available_at,
            available_at=available_at,
            fetched_at=fetched_at,
            source="Yahoo Finance adjusted OHLCV (prototype)",
            source_url=metadata["source_url"],
            vendor_record_id=f"{ticker}.{event_date}.{metric}",
            payload_sha256=metadata["payload_sha256"],
            raw_path=metadata["raw_path"],
            value=float(value),
            unit=unit,
        )

    records = [
        make_record(field.lower(), latest[field], "USD" if field != "Volume" else "shares")
        for field in ("Open", "High", "Low", "Close", "Volume")
    ]
    for indicator in INDICATORS:
        unit = "index" if indicator == "rsi" else "USD"
        records.append(make_record(indicator, latest_stock[indicator], unit))
    for _, row in df.tail(30).iterrows():
        records.append(make_record("daily_close", row["Close"], "USD", row["Date"].date()))
    return records


def download_market_snapshot(
    ticker: str, *, start: date, end: date, storage: Path
):
    """Download one immutable OHLCV snapshot for reuse across many decision dates."""
    import pandas as pd
    import yfinance as yf

    index_path = (
        storage / "data" / "raw" / "market_snapshots" / f"{ticker}_{start}_{end}.json"
    )
    if index_path.exists():
        metadata = json.loads(index_path.read_text())
        raw_path = Path(metadata["raw_path"])
        payload = raw_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
            raise ValueError(f"Cached market snapshot hash mismatch: {ticker}")
        return pd.read_csv(raw_path), metadata

    frame = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    if frame.empty:
        raise RuntimeError(f"Yahoo Finance returned no rows for {ticker}")
    csv_payload = frame.reset_index().to_csv(index=False).encode()
    digest = hashlib.sha256(csv_payload).hexdigest()
    raw_path = storage / "data" / "raw" / f"market-{digest}.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        temporary = raw_path.with_suffix(".csv.tmp")
        temporary.write_bytes(csv_payload)
        temporary.replace(raw_path)
    metadata = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "payload_sha256": digest,
        "raw_path": str(raw_path),
        "source_url": f"https://finance.yahoo.com/quote/{ticker}/history",
    }
    write_json_atomic(index_path, metadata)
    return frame.reset_index(), metadata


def augment_market_file(
    source: Path,
    *,
    storage: Path,
    output: Path | None = None,
    snapshot: tuple | None = None,
) -> Path:
    payload = source.read_bytes()
    bundle = EvidenceBundle.model_validate_json(payload)
    if snapshot is None:
        start = bundle.decision_time.date() - timedelta(days=450)
        end = bundle.decision_time.date() + timedelta(days=1)
        frame, metadata = download_market_snapshot(
            bundle.ticker, start=start, end=end, storage=storage
        )
    else:
        frame, metadata = snapshot
    market_records = calculate_market_records(frame, bundle, metadata)
    augmented = bundle.model_copy(
        update={
            "records": [record for record in bundle.records if record.modality != "market"]
            + market_records
        }
    )
    augmented = EvidenceBundle.model_validate(augmented.model_dump())
    target = output or source.with_name("evidence_with_market.json")
    write_json_atomic(target, augmented.model_dump(mode="json"))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Add historical market evidence")
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = augment_market_file(args.evidence, storage=args.storage, output=args.output)
    result = json.loads(output.read_text())
    market_count = sum(record["modality"] == "market" for record in result["records"])
    print(f"Market evidence: {output}")
    print(f"Market records: {market_count}")


if __name__ == "__main__":
    main()
