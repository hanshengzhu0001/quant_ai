"""Build an immutable, leakage-audited evidence/label training manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from quant_ai.evidence_extractor import EXTRACTOR_VERSION, CompactEvidenceBundle
from quant_ai.evidence_quality import audit_evidence_coverage
from quant_ai.provenance import sha256_file, write_json_atomic
from quant_ai.trading_r1_labels import LABEL_VERSION

DATASET_VERSION = "evidence-label-dataset-v1"
MODALITIES = ("market", "fundamentals", "macro", "news", "regulatory")


def choose_validation_end(
    labels: dict[str, Any], *, target_validation: int, target_test: int
) -> date:
    """Choose the earliest leakage-safe boundary that makes both holdouts feasible."""
    train_end = date.fromisoformat(labels["train_end"])
    rows = [
        row
        for row in labels.get("records", [])
        if row.get("split") == "test" and row.get("label") and row.get("label_end_date")
    ]
    candidates = sorted(
        {date.fromisoformat(row["label_end_date"]) for row in rows if row["label_end_date"]}
    )
    for boundary in candidates:
        if boundary <= train_end:
            continue
        validation = sum(
            date.fromisoformat(row["decision_date"]) <= boundary
            and date.fromisoformat(row["label_end_date"]) <= boundary
            for row in rows
        )
        test = sum(date.fromisoformat(row["decision_date"]) > boundary for row in rows)
        if validation >= target_validation and test >= target_test:
            return boundary
    raise ValueError(
        "No validation boundary can satisfy "
        f"validation={target_validation} and test={target_test} with current labels"
    )


def _split_label(row: dict[str, Any], validation_end: date) -> tuple[str | None, str | None]:
    if not row.get("label") or not row.get("label_end_date"):
        return None, "label_unavailable_or_unmatured"
    decision = date.fromisoformat(row["decision_date"])
    maturity = date.fromisoformat(row["label_end_date"])
    if maturity < decision:
        return None, "label_maturity_precedes_decision"
    if row.get("split") == "purged":
        return None, "label_calibration_boundary_purged"
    if row.get("split") == "train":
        return "train", None
    if row.get("split") != "test":
        return None, "unknown_label_split"
    if decision <= validation_end:
        if maturity > validation_end:
            return None, "validation_crosses_test_boundary"
        return "validation", None
    return "test", None


def _evenly_spaced(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: row["decision_date"])
    if len(ordered) <= limit:
        return ordered
    if limit == 1:
        return [ordered[len(ordered) // 2]]
    indexes = [round(index * (len(ordered) - 1) / (limit - 1)) for index in range(limit)]
    return [ordered[index] for index in indexes]


def _expansion_plan(
    eligible_missing: list[dict[str, Any]],
    accepted: list[dict[str, Any]],
    *,
    collectible_tickers: set[str],
    target_train: int,
    target_validation: int,
    target_test: int,
) -> dict[str, Any]:
    by_split_ticker: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    unsupported = Counter()
    for row in eligible_missing:
        if row["ticker"] not in collectible_tickers:
            unsupported[row["ticker"]] += 1
            continue
        by_split_ticker[(row["dataset_split"], row["ticker"])].append(row)
    tickers = sorted(collectible_tickers)
    targets = {
        "train": target_train,
        "validation": target_validation,
        "test": target_test,
    }
    selected: list[dict[str, Any]] = []
    shortfalls: dict[str, int] = {}
    for split, total in targets.items():
        base, remainder = divmod(total, len(tickers) or 1)
        chosen = 0
        existing = sum(row["dataset_split"] == split for row in accepted)
        for index, ticker in enumerate(tickers):
            desired = base + (1 if index < remainder else 0)
            already = sum(
                row["dataset_split"] == split and row["ticker"] == ticker for row in accepted
            )
            quota = max(0, desired - already)
            rows = _evenly_spaced(by_split_ticker[(split, ticker)], quota)
            chosen += len(rows)
            selected.extend(
                {
                    "ticker": row["ticker"],
                    "decision_date": row["decision_date"],
                    "label_end_date": row["label_end_date"],
                    "dataset_split": split,
                }
                for row in rows
            )
        shortfalls[split] = max(0, total - existing - chosen)
    return {
        "targets": targets,
        "selected_count": len(selected),
        "shortfalls": shortfalls,
        "collectible_tickers": tickers,
        "unsupported_label_rows_by_ticker": dict(unsupported),
        "dates": selected,
        "policy": (
            "Evenly spaced mature label dates, balanced across available tickers. "
            "This is a collection plan, not a random sample or performance result."
        ),
    }


def build_training_dataset(
    *,
    labels_path: Path,
    evidence_root: Path,
    output_dir: Path,
    validation_end: date,
    target_train: int = 1000,
    target_validation: int = 120,
    target_test: int = 120,
    collectible_tickers: set[str] | None = None,
) -> Path:
    """Join exact-date compacts and mature labels; refuse ambiguous/future inputs."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite dataset directory: {output_dir}")
    labels_bytes = labels_path.read_bytes()
    labels = json.loads(labels_bytes)
    if labels.get("label_version") != LABEL_VERSION:
        raise ValueError(f"Expected label_version {LABEL_VERSION}")
    train_end = date.fromisoformat(labels["train_end"])
    collectible_tickers = collectible_tickers or {"AAPL"}
    if validation_end <= train_end:
        raise ValueError("validation_end must be after label train_end")

    compact_candidates: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    discovery_rejections: list[dict[str, str]] = []
    for path in sorted(evidence_root.glob("**/evidence_compact.json")):
        try:
            payload = path.read_bytes()
            bundle = CompactEvidenceBundle.model_validate_json(payload)
        except (OSError, ValueError) as exc:
            discovery_rejections.append(
                {"path": str(path), "reason": f"invalid_compact: {type(exc).__name__}: {exc}"}
            )
            continue
        key = (bundle.ticker, bundle.decision_time.date().isoformat())
        compact_candidates[key].append(
            {
                "path": path,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bundle": bundle,
            }
        )

    selected_compacts: dict[tuple[str, str], dict[str, Any]] = {}
    ambiguous_keys: set[tuple[str, str]] = set()
    for key, candidates in compact_candidates.items():
        current = [
            item for item in candidates if item["bundle"].extractor_version == EXTRACTOR_VERSION
        ]
        if not current:
            continue
        semantic_hashes = {
            hashlib.sha256(
                json.dumps(
                    [fact.model_dump(mode="json") for fact in item["bundle"].facts],
                    sort_keys=True,
                    default=str,
                ).encode()
            ).hexdigest()
            for item in current
        }
        if len(semantic_hashes) > 1:
            ambiguous_keys.add(key)
            continue
        selected_compacts[key] = max(current, key=lambda item: item["bundle"].generated_at)

    rejection_counts: Counter[str] = Counter()
    rejection_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    eligible_missing: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    jsonl_rows: list[dict[str, Any]] = []
    label_capacity: Counter[str] = Counter()
    label_capacity_by_ticker: Counter[tuple[str, str]] = Counter()
    for label_row in labels.get("records", []):
        capacity_split, capacity_rejection = _split_label(label_row, validation_end)
        if not capacity_rejection:
            label_capacity[capacity_split] += 1
            label_capacity_by_ticker[(capacity_split, str(label_row["ticker"]))] += 1

    def reject(reason: str, row: dict[str, Any]) -> None:
        rejection_counts[reason] += 1
        if len(rejection_examples[reason]) < 10:
            rejection_examples[reason].append(
                {key: row.get(key) for key in ("ticker", "decision_date", "label_end_date")}
            )

    seen_labels: set[tuple[str, str]] = set()
    for row in labels.get("records", []):
        key = (str(row.get("ticker")), str(row.get("decision_date")))
        if key in seen_labels:
            raise ValueError(f"Duplicate label key: {key}")
        seen_labels.add(key)
        split, split_rejection = _split_label(row, validation_end)
        if split_rejection:
            reject(split_rejection, row)
            continue
        enriched = {**row, "dataset_split": split}
        if key in ambiguous_keys:
            reject("ambiguous_current_compacts", row)
            continue
        compact = selected_compacts.get(key)
        if compact is None:
            reject("missing_current_compact", row)
            eligible_missing.append(enriched)
            continue
        bundle: CompactEvidenceBundle = compact["bundle"]
        decision = date.fromisoformat(row["decision_date"])
        if bundle.decision_time.date() != decision:
            reject("compact_decision_date_mismatch", row)
            continue
        future = sorted(fact.fact_id for fact in bundle.facts if fact.as_of > decision)
        if future:
            reject("future_evidence", row)
            continue
        coverage = audit_evidence_coverage(bundle)
        if not coverage["eligible_for_paid_prediction"]:
            reject("evidence_coverage_failed", row)
            continue
        counts = Counter(fact.modality for fact in bundle.facts)
        sample = {
            "sample_id": f"{key[0]}.{key[1]}",
            "ticker": key[0],
            "decision_time": bundle.decision_time.isoformat(),
            "label_end_date": row["label_end_date"],
            "dataset_split": split,
            "label": row["label"],
            "weighted_signal": row["weighted_signal"],
            "compact_path": str(compact["path"]),
            "compact_sha256": compact["sha256"],
            "extractor_version": bundle.extractor_version,
            "modality_counts": {name: counts[name] for name in MODALITIES},
        }
        samples.append(sample)
        jsonl_rows.append(
            {
                "sample_id": sample["sample_id"],
                "split": split,
                "input": {
                    "ticker": bundle.ticker,
                    "decision_time": bundle.decision_time.isoformat(),
                    "facts": [fact.model_dump(mode="json") for fact in bundle.facts],
                },
                "target": {
                    "action": row["label"],
                    "label_end_date": row["label_end_date"],
                    "weighted_signal": row["weighted_signal"],
                },
                "provenance": {
                    "compact_sha256": compact["sha256"],
                    "labels_sha256": hashlib.sha256(labels_bytes).hexdigest(),
                },
            }
        )

    samples.sort(key=lambda item: (item["dataset_split"], item["ticker"], item["decision_time"]))
    jsonl_rows.sort(key=lambda item: item["sample_id"])
    split_counts = Counter(sample["dataset_split"] for sample in samples)
    ticker_counts = Counter(sample["ticker"] for sample in samples)
    modality_totals = {
        split: {
            modality: sum(
                sample["modality_counts"][modality]
                for sample in samples
                if sample["dataset_split"] == split
            )
            for modality in MODALITIES
        }
        for split in ("train", "validation", "test")
    }
    plan = _expansion_plan(
        eligible_missing,
        samples,
        collectible_tickers=collectible_tickers,
        target_train=target_train,
        target_validation=target_validation,
        target_test=target_test,
    )
    ready = (
        split_counts["train"] >= target_train
        and split_counts["validation"] >= target_validation
        and split_counts["test"] >= target_test
    )
    manifest = {
        "schema_version": 1,
        "dataset_version": DATASET_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ready_for_sft": ready,
        "readiness_requirements": {
            "train": target_train,
            "validation": target_validation,
            "test": target_test,
        },
        "boundaries": {
            "label_calibration_end": train_end.isoformat(),
            "validation_end": validation_end.isoformat(),
        },
        "mature_label_capacity": {
            "by_split": dict(label_capacity),
            "by_split_and_ticker": {
                f"{split}:{ticker}": count
                for (split, ticker), count in sorted(label_capacity_by_ticker.items())
            },
            "gate_feasible_with_current_labels": {
                "train": label_capacity["train"] >= target_train,
                "validation": label_capacity["validation"] >= target_validation,
                "test": label_capacity["test"] >= target_test,
            },
        },
        "sources": {
            "labels_path": str(labels_path),
            "labels_sha256": hashlib.sha256(labels_bytes).hexdigest(),
            "label_price_source_sha256": labels.get("source_sha256"),
            "evidence_root": str(evidence_root),
            "required_label_version": LABEL_VERSION,
            "required_extractor_version": EXTRACTOR_VERSION,
        },
        "accepted": {
            "total": len(samples),
            "by_split": dict(split_counts),
            "by_ticker": dict(ticker_counts),
            "modality_fact_totals_by_split": modality_totals,
            "samples": samples,
        },
        "rejected": {
            "counts": dict(rejection_counts),
            "examples": dict(rejection_examples),
            "compact_discovery_errors": discovery_rejections[:20],
            "ambiguous_keys": [list(key) for key in sorted(ambiguous_keys)],
        },
        "evidence_expansion_plan": plan,
        "collection_capability": {
            "supported_tickers": sorted(collectible_tickers),
            "ready_for_queue_execution": not any(plan["shortfalls"].values()),
            "reason": ("Only tickers with a point-in-time evidence profile may enter the queue."),
        },
        "limitations": [
            "Labels contain future outcomes and are stored only in target fields.",
            "Evidence is joined only on exact ticker and decision date.",
            "Validation outcomes must mature by validation_end; crossing rows are purged.",
            "A manifest is training-ready only when every split reaches its declared target.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    dataset_path = output_dir / "dataset.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in jsonl_rows),
        encoding="utf-8",
    )
    manifest["outputs"] = {
        "dataset_jsonl": str(dataset_path),
        "dataset_jsonl_sha256": sha256_file(dataset_path),
    }
    manifest_path = output_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    (output_dir / "manifest.sha256").write_text(sha256_file(manifest_path) + "\n")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-end", type=date.fromisoformat, required=True)
    parser.add_argument("--target-train", type=int, default=1000)
    parser.add_argument("--target-validation", type=int, default=120)
    parser.add_argument("--target-test", type=int, default=120)
    parser.add_argument("--collectible-ticker", action="append", default=["AAPL"])
    args = parser.parse_args()
    print(
        build_training_dataset(
            labels_path=args.labels,
            evidence_root=args.evidence_root,
            output_dir=args.output_dir,
            validation_end=args.validation_end,
            target_train=args.target_train,
            target_validation=args.target_validation,
            target_test=args.target_test,
            collectible_tickers=set(args.collectible_ticker),
        )
    )


if __name__ == "__main__":
    main()
