from __future__ import annotations

import argparse
import hashlib
import os
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from quant_ai.audit import audit_manifest
from quant_ai.config import load_config
from quant_ai.grounding import ground_manifest
from quant_ai.provenance import base_manifest, write_json_atomic

UPSTREAM_REVISION = "01477f9afb7a47b849ed4c9259d3a9a4738d9fda"
TICKER_PATTERN = re.compile(r"^[A-Za-z0-9^.=_-]{1,32}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one pinned TradingAgents baseline")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--date", required=True, help="Decision date in YYYY-MM-DD")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--root", default=None, help="Project root (auto-detected by default)")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--storage", help="Persistent output root, e.g. a mounted Drive folder")
    return parser.parse_args()


def validate_inputs(ticker: str, decision_date: str) -> tuple[str, date]:
    normalized = ticker.strip().upper()
    if not TICKER_PATTERN.fullmatch(normalized):
        raise ValueError(f"unsafe or unsupported ticker: {ticker!r}")
    parsed = date.fromisoformat(decision_date)
    if parsed > date.today():
        raise ValueError("decision date cannot be in the future")
    return normalized, parsed


def run(args: argparse.Namespace) -> Path:
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env")
    config_path = (root / args.config).resolve()
    experiment = load_config(config_path)
    ticker, decision_date = validate_inputs(args.ticker, args.date)
    experiment.assert_historical_safety()

    upstream = root / "vendor" / "TradingAgents"
    if not upstream.exists():
        raise RuntimeError("TradingAgents submodule is missing; run git submodule update --init")

    manifest = base_manifest(root=root, config_path=config_path)
    if manifest["tradingagents_revision"] != UPSTREAM_REVISION:
        raise RuntimeError(
            "upstream revision mismatch: expected "
            f"{UPSTREAM_REVISION}, got {manifest['tradingagents_revision']}"
        )

    storage = Path(getattr(args, "storage", None) or root).resolve()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    run_dir = storage / "artifacts" / "baseline" / f"{decision_date}_{ticker}_{run_id}"
    config_id = hashlib.sha256(experiment.model_dump_json().encode()).hexdigest()[:16]
    ta_config = experiment.to_tradingagents(
        results_dir=run_dir / "upstream_logs",
        cache_dir=storage / "data" / "cache" / config_id,
    )
    # Separate historical runs from the upstream shared reflection memory.
    ta_config["memory_log_path"] = str(run_dir / "memory.md")

    # Import lazily so configuration and provenance tests do not require the
    # heavy upstream dependency tree.
    started = time.perf_counter()
    status = "succeeded"
    error: str | None = None
    state = None
    decision = None
    write_json_atomic(
        run_dir / "manifest.json",
        {
            **manifest,
            "status": "running",
            "run_id": run_id,
            "experiment": experiment.model_dump(mode="json"),
        },
    )
    try:
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        merged_config = DEFAULT_CONFIG.copy()
        merged_config.update(ta_config)
        graph = TradingAgentsGraph(
            selected_analysts=experiment.analysts,
            debug=args.debug,
            config=merged_config,
        )
        state, decision = graph.propagate(ticker, decision_date.isoformat())
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        payload = {
            **manifest,
            "run_id": run_id,
            "status": status,
            "error": error,
            "request": {"ticker": ticker, "decision_date": decision_date.isoformat()},
            "experiment": experiment.model_dump(mode="json"),
            "effective_upstream_config": ta_config,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "decision": decision,
            "state": state,
            "environment_presence": {
                name: bool(os.getenv(name))
                for name in (
                    "OPENAI_API_KEY",
                    "GOOGLE_API_KEY",
                    "ANTHROPIC_API_KEY",
                    "DEEPSEEK_API_KEY",
                    "FRED_API_KEY",
                )
            },
        }
        write_json_atomic(run_dir / "manifest.json", payload)
        # Always leave a self-describing artifact, including after upstream
        # failures. These steps are deterministic and make no provider calls.
        write_json_atomic(run_dir / "audit.json", audit_manifest(payload))
        write_json_atomic(run_dir / "grounding.json", ground_manifest(payload))
    return run_dir


def main() -> None:
    run_dir = run(parse_args())
    print(f"Baseline artifact: {run_dir}")


if __name__ == "__main__":
    main()
