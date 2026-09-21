"""Checkpointed CPU evidence materialization for an immutable readiness queue."""

from __future__ import annotations

import argparse
import json
import urllib.error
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
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def restore_materialization(checkpoint_path: Path) -> dict[str, Any]:
    """Restore the original immutable inputs, never rebuild a queue during resume."""
    manifest = json.loads(checkpoint_path.read_text())
    if manifest.get("materializer_version") != MATERIALIZER_VERSION:
        raise ValueError("Incompatible materializer checkpoint")
    readiness_path = Path(manifest["readiness_path"])
    if sha256_file(readiness_path) != manifest["readiness_sha256"]:
        raise ValueError("Original readiness manifest was modified")
    readiness = json.loads(readiness_path.read_text())
    labels_path = Path(readiness["sources"]["labels_path"])
    if sha256_file(labels_path) != readiness["sources"]["labels_sha256"]:
        raise ValueError("Original labels were modified")
    if manifest["queue"] != _queue(readiness):
        raise ValueError("Checkpoint queue differs from readiness manifest")
    for key, result in manifest["results"].items():
        if result.get("status") in {"eligible", "blocked"}:
            if sha256_file(Path(result["compact_path"])) != result["compact_sha256"]:
                raise ValueError(f"Checkpoint compact was modified: {key}")
    return {
        "readiness_path": readiness_path,
        "labels_path": labels_path,
        "validation_end": date.fromisoformat(readiness["boundaries"]["validation_end"]),
    }


def run_materialization_batches(*, batches: int = 1, **kwargs) -> Path:
    """Run a bounded number of checkpointed batches; stop on no progress."""
    if not 1 <= batches <= 30:
        raise ValueError("batches must be between 1 and 30")
    path = kwargs["checkpoint_path"]
    for index in range(batches):
        before = path.read_bytes() if path.exists() else None
        materialize_evidence_queue(**kwargs)
        report = json.loads(path.read_text())
        print(f"Batch {index + 1}/{batches}: {report['summary']}", flush=True)
        if report["summary"]["pending"] == 0 or path.read_bytes() == before:
            break
    return path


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

    # A completed migration is recorded in the checkpoint. Subsequent batches
    # jump directly to pending rows instead of hashing every cached compact.
    if manifest.get("extractor_version") != EXTRACTOR_VERSION:
        _migrate_cached_evidence(manifest, queue, checkpoint_path)

    pending = [
        row
        for row in queue
        if (
            manifest["results"].get(f"{row['ticker']}.{row['decision_date']}", {}).get("status")
            not in {"eligible", "blocked"}
            and manifest["results"].get(
                f"{row['ticker']}.{row['decision_date']}", {}
            ).get("attempts", 0)
            < (10 if manifest["results"].get(
                f"{row['ticker']}.{row['decision_date']}", {}
            ).get("retryable") else 3)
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
                "evidence_path": str(evidence_path),
                "compact_sha256": sha256_file(compact_path),
                "counts": audit["counts"],
                "blockers": audit["blockers"],
                "warnings": audit["warnings"],
            }
        except Exception as exc:
            attempts = manifest["results"].get(key, {}).get("attempts", 0) + 1
            retryable = isinstance(exc, urllib.error.HTTPError) and exc.code in TRANSIENT_HTTP_CODES
            manifest["results"][key] = {
                **row,
                "status": "failed",
                "attempts": attempts,
                "retryable": retryable,
                "error": f"{type(exc).__name__}: {exc}",
            }
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["summary"] = _summary(manifest, queue)
        write_json_atomic(checkpoint_path, manifest)
        print(key, manifest["results"][key]["status"], flush=True)
    return checkpoint_path


def _migrate_cached_evidence(
    manifest: dict[str, Any], queue: list[dict[str, str]], checkpoint_path: Path
) -> None:
    """Re-extract old-version compacts once while preserving prior artifacts."""
    for key, previous in list(manifest["results"].items()):
        if previous.get("status") not in {"eligible", "blocked"}:
            continue
        compact_path = Path(previous["compact_path"])
        if sha256_file(compact_path) != previous["compact_sha256"]:
            raise ValueError(f"Checkpoint compact was modified: {key}")
        compact = json.loads(compact_path.read_text())
        if compact.get("extractor_version") == EXTRACTOR_VERSION:
            continue
        source = Path(previous.get(
            "evidence_path", str(compact_path.parent / "evidence_with_market.json")
        ))
        repaired_path = source.parent / EXTRACTOR_VERSION / "evidence_compact.json"
        if not repaired_path.exists():
            extract_file(source, output=repaired_path)
        audit = json.loads(audit_file(repaired_path).read_text())
        manifest.setdefault("repair_history", []).append({"sample_id": key, **previous})
        manifest["results"][key] = {
            **previous,
            "evidence_path": str(source),
            "compact_path": str(repaired_path),
            "compact_sha256": sha256_file(repaired_path),
            "status": "eligible" if audit["eligible_for_paid_prediction"] else "blocked",
            "counts": audit["counts"], "blockers": audit["blockers"],
            "warnings": audit["warnings"],
        }
        manifest["summary"] = _summary(manifest, queue)
        write_json_atomic(checkpoint_path, manifest)
        print(key, "cached evidence repaired:", manifest["results"][key]["status"], flush=True)
    manifest["extractor_version"] = EXTRACTOR_VERSION
    manifest["migration_completed_at"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(checkpoint_path, manifest)


def _summary(manifest: dict[str, Any], queue: list[dict[str, str]]) -> dict[str, int]:
    counts = Counter(item.get("status") for item in manifest["results"].values())
    terminal_failures = sum(
        item.get("status") == "failed"
        and item.get("attempts", 0) >= (10 if item.get("retryable") else 3)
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
