"""Bounded CPU issuer-evidence pilot with checkpoints; no model calls."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from quant_ai.evidence_builder import BuildConfig, RawCache, build_evidence
from quant_ai.evidence_extractor import extract_file
from quant_ai.evidence_quality import audit_file
from quant_ai.market_evidence import augment_market_file
from quant_ai.provenance import sha256_file, write_json_atomic

# Probe known diagnostic periods, not a new performance holdout.
PILOT = {
    "AAPL": ("0000320193", ["2024-10-24", "2024-11-08"]),
    "MSFT": ("0000789019", ["2024-10-24", "2024-11-08"]),
    "NVDA": ("0001045810", ["2024-11-20", "2024-11-22"]),
}


def run_pilot(
    *,
    storage: Path,
    sec_user_agent: str,
    fred_api_key: str,
    manifest_path: Path,
    max_dates: int = 6,
) -> Path:
    from datetime import date, time
    from zoneinfo import ZoneInfo

    if not 1 <= max_dates <= 6:
        raise ValueError("Pilot is bounded to 1–6 dates")
    if "@" not in sec_user_agent or not fred_api_key:
        raise ValueError("SEC contact User-Agent and FRED key are required")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("pilot_version") != "issuer-pilot-v2":
            raise ValueError("Stale pilot checkpoint: clear RESUME_MANIFEST to create a new v2 run")
    else:
        manifest = {
            "pilot_version": "issuer-pilot-v2",
            "purpose": "diagnostic; not SFT-ready",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "makes_llm_calls": False,
            "dates": {},
            "unsupported": {"SPY": "ETF holdings/NAV evidence profile not implemented"},
        }
    # Pilot evidence lives outside the production dataset discovery root.
    pilot_storage = manifest_path.parent / "materialized"
    discovery = RawCache(pilot_storage / "data" / "raw" / "sec_discovery")
    attempted = 0
    for ticker, (cik, days) in PILOT.items():
        for day in days:
            key = f"{ticker}.{day}"
            previous = manifest["dates"].get(key, {})
            if previous.get("status") in {"eligible", "blocked"}:
                path = Path(previous["compact_path"])
                if path.exists() and sha256_file(path) == previous["compact_sha256"]:
                    continue
                raise ValueError(f"Checkpoint artifact missing or modified: {key}")
            if attempted >= max_dates:
                break
            attempted += 1
            try:
                cutoff = datetime.combine(
                    date.fromisoformat(day), time(16), tzinfo=ZoneInfo("America/New_York")
                )
                config = BuildConfig(
                    ticker=ticker,
                    cik=cik,
                    decision_time=cutoff,
                    fred_series=["CPIAUCSL", "UNRATE", "FEDFUNDS", "DGS10"],
                )
                run_dir = build_evidence(
                    config,
                    storage=pilot_storage,
                    sec_user_agent=sec_user_agent,
                    fred_api_key=fred_api_key,
                    discovery_cache=discovery,
                )
                evidence = augment_market_file(run_dir / "evidence.json", storage=pilot_storage)
                compact_path = extract_file(evidence)
                audit = json.loads(audit_file(compact_path).read_text())
                compact = json.loads(compact_path.read_text())
                manifest["dates"][key] = {
                    "status": "eligible" if audit["eligible_for_paid_prediction"] else "blocked",
                    "compact_path": str(compact_path),
                    "compact_sha256": sha256_file(compact_path),
                    "counts": audit["counts"],
                    "blockers": audit["blockers"],
                    "warnings": audit["warnings"],
                    "fundamentals": [
                        f for f in compact["facts"] if f["modality"] == "fundamentals"
                    ],
                }
            except Exception as exc:
                manifest["dates"][key] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            write_json_atomic(manifest_path, manifest)
            print(key, manifest["dates"][key]["status"], flush=True)
    manifest["summary"] = {
        status: sum(r["status"] == status for r in manifest["dates"].values())
        for status in ("eligible", "blocked", "failed")
    }
    manifest["remaining_dates"] = 6 - len(manifest["dates"])
    manifest["evidence_root"] = str(pilot_storage / "artifacts" / "evidence")
    write_json_atomic(manifest_path, manifest)
    return manifest_path
