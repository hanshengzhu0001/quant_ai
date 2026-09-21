"""Checkpointed CPU evidence materialization for an immutable readiness queue."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from quant_ai.evidence_builder import BuildConfig, RawCache, build_evidence
from quant_ai.evidence_extractor import EXTRACTOR_VERSION, extract_file
from quant_ai.evidence_quality import audit_file
from quant_ai.market_evidence import augment_market_file, download_market_snapshot
from quant_ai.provenance import sha256_file, write_json_atomic

MATERIALIZER_VERSION = "evidence-materializer-v1"
SUPPORTED_ISSUERS = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
}
EXCLUDED_TICKERS = {
    "SPY": "ETF profile requires historical holdings/NAV evidence and is excluded from SFT v1"
}
FRED_SERIES = ("CPIAUCSL", "UNRATE", "FEDFUNDS", "DGS10")


def _queue(readiness: dict[str, Any]) -> list[dict[str, str]]:
    rows = readiness.get("evidence_expansion_plan", {}).get("dates", [])
    seen = set()
    result = []
    for row in rows:
        key = (str(row["ticker"]), str(row["decision_date"]))
        if key in seen:
            raise ValueError(f"Duplicate materialization key: {key}")
        seen.add(key)
        if key[0] in EXCLUDED_TICKERS:
            continue
        if key[0] not in SUPPORTED_ISSUERS:
            raise ValueError(f"No issuer profile for {key[0]}")
        result.append(
            {
                "ticker": key[0],
                "decision_date": key[1],
                "dataset_split": str(row["dataset_split"]),
                "label_end_date": str(row["label_end_date"]),
            }
        )
    # Date-major ordering lets all issuers reuse identical FRED vintage responses
    # within the same bounded batch.
    return sorted(result, key=lambda item: (item["decision_date"], item["ticker"]))


def _new_manifest(readiness_path: Path, queue: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "materializer_version": MATERIALIZER_VERSION,
        "extractor_version": EXTRACTOR_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "readiness_path": str(readiness_path),
        "readiness_sha256": sha256_file(readiness_path),
        "supported_issuers": SUPPORTED_ISSUERS,
        "excluded_tickers": EXCLUDED_TICKERS,
        "queue": queue,
        "results": {},
        "makes_llm_calls": False,
    }


def materialize_evidence_queue(
    *,
    readiness_path: Path,
    storage: Path,
    checkpoint_path: Path,
    sec_user_agent: str,
    fred_api_key: str,
    max_samples: int = 50,
) -> Path:
    """Materialize at most max_samples pending rows and atomically checkpoint each row."""
    if max_samples < 1 or max_samples > 250:
        raise ValueError("max_samples must be between 1 and 250")
    if "@" not in sec_user_agent or not fred_api_key:
        raise ValueError("SEC contact User-Agent and FRED key are required")
    readiness = json.loads(readiness_path.read_text())
    queue = _queue(readiness)
    if checkpoint_path.exists():
        manifest = json.loads(checkpoint_path.read_text())
        if manifest.get("materializer_version") != MATERIALIZER_VERSION:
            raise ValueError("Incompatible materializer checkpoint")
        if manifest.get("readiness_sha256") != sha256_file(readiness_path):
            raise ValueError("Checkpoint belongs to a different readiness manifest")
        if manifest.get("queue") != queue:
            raise ValueError("Checkpoint queue differs from readiness manifest")
    else:
        manifest = _new_manifest(readiness_path, queue)

    pending = [
        row
        for row in queue
        if (
            manifest["results"].get(f"{row['ticker']}.{row['decision_date']}", {}).get("status")
            not in {"eligible", "blocked"}
            and manifest["results"].get(
                f"{row['ticker']}.{row['decision_date']}", {}
            ).get("attempts", 0)
            < 3
        )
    ][:max_samples]
    if not pending:
        manifest["summary"] = _summary(manifest, queue)
        write_json_atomic(checkpoint_path, manifest)
        return checkpoint_path

    snapshots = {}
    for ticker in sorted({row["ticker"] for row in pending}):
        ticker_rows = [row for row in queue if row["ticker"] == ticker]
        earliest = date.fromisoformat(ticker_rows[0]["decision_date"])
        latest = date.fromisoformat(ticker_rows[-1]["decision_date"])
        snapshots[ticker] = download_market_snapshot(
            ticker,
            start=earliest - timedelta(days=450),
            end=latest + timedelta(days=2),
            storage=storage,
        )

    discovery = RawCache(storage / "data" / "raw" / "sec_discovery" / "shared-v1")
    for row in pending:
        key = f"{row['ticker']}.{row['decision_date']}"
        try:
            cutoff = datetime.combine(
                date.fromisoformat(row["decision_date"]),
                time(16),
                tzinfo=ZoneInfo("America/New_York"),
            )
            output = build_evidence(
                BuildConfig(
                    ticker=row["ticker"],
                    cik=SUPPORTED_ISSUERS[row["ticker"]],
                    decision_time=cutoff,
                    fred_series=list(FRED_SERIES),
                ),
                storage=storage,
                sec_user_agent=sec_user_agent,
                fred_api_key=fred_api_key,
                discovery_cache=discovery,
            )
            evidence_path = augment_market_file(
                output / "evidence.json",
                storage=storage,
                snapshot=snapshots[row["ticker"]],
            )
            compact_path = extract_file(evidence_path)
            audit = json.loads(audit_file(compact_path).read_text())
            manifest["results"][key] = {
                **row,
                "status": "eligible" if audit["eligible_for_paid_prediction"] else "blocked",
                "compact_path": str(compact_path),
                "compact_sha256": sha256_file(compact_path),
                "counts": audit["counts"],
                "blockers": audit["blockers"],
                "warnings": audit["warnings"],
            }
        except Exception as exc:
            attempts = manifest["results"].get(key, {}).get("attempts", 0) + 1
            manifest["results"][key] = {
                **row,
                "status": "failed",
                "attempts": attempts,
                "error": f"{type(exc).__name__}: {exc}",
            }
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["summary"] = _summary(manifest, queue)
        write_json_atomic(checkpoint_path, manifest)
        print(key, manifest["results"][key]["status"], flush=True)
    return checkpoint_path


def _summary(manifest: dict[str, Any], queue: list[dict[str, str]]) -> dict[str, int]:
    counts = Counter(item.get("status") for item in manifest["results"].values())
    terminal_failures = sum(
        item.get("status") == "failed" and item.get("attempts", 0) >= 3
        for item in manifest["results"].values()
    )
    finished = counts["eligible"] + counts["blocked"] + terminal_failures
    return {
        "total": len(queue),
        "eligible": counts["eligible"],
        "blocked": counts["blocked"],
        "failed": counts["failed"],
        "terminal_failed": terminal_failures,
        "pending": len(queue) - finished,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=50)
    args = parser.parse_args()
    import os

    print(
        materialize_evidence_queue(
            readiness_path=args.readiness,
            storage=args.storage,
            checkpoint_path=args.checkpoint,
            sec_user_agent=os.getenv("SEC_USER_AGENT", ""),
            fred_api_key=os.getenv("FRED_API_KEY", ""),
            max_samples=args.max_samples,
        )
    )


if __name__ == "__main__":
    main()
