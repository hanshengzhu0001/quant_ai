"""Validate a frozen readiness artifact and prepare decision-only SFT records."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from quant_ai.evidence_extractor import CompactEvidenceBundle
from quant_ai.provenance import sha256_file, write_json_atomic

SFT_PREP_VERSION = "decision-only-sft-v1"
DECISION_LABELS = ("STRONG_SELL", "SELL", "HOLD", "BUY", "STRONG_BUY")
SYSTEM_PROMPT = (
    "You are a financial decision classifier. Use only the supplied point-in-time "
    "evidence. Predict the frozen weighted forward-return class and respond with exactly "
    "one label: STRONG_SELL, SELL, HOLD, BUY, or STRONG_BUY. Do not provide reasoning."
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def _fact_payload(bundle: CompactEvidenceBundle) -> list[dict[str, Any]]:
    return [fact.model_dump(mode="json") for fact in bundle.facts]


def _user_prompt(row: dict[str, Any]) -> str:
    evidence = []
    for fact in row["input"]["facts"]:
        evidence.append(
            f"- [{fact['fact_id']}] modality={fact['modality']} as_of={fact['as_of']}: "
            f"{fact['statement']}"
        )
    return (
        f"Ticker: {row['input']['ticker']}\n"
        f"Decision time: {row['input']['decision_time']}\n"
        "Forecast target: frozen five-class weighted forward-return decision label "
        "using 3/7/15-trading-day outcomes.\n"
        "Point-in-time evidence:\n"
        + "\n".join(evidence)
        + "\nDecision label:"
    )


def validate_and_prepare_sft(*, readiness_manifest: Path, output_dir: Path) -> Path:
    """Verify every source byte and emit immutable prompt/completion split files."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite SFT preparation directory: {output_dir}")

    sidecar = readiness_manifest.with_name("manifest.sha256")
    if not sidecar.exists():
        raise ValueError(f"Missing readiness manifest hash sidecar: {sidecar}")
    manifest_hash = sha256_file(readiness_manifest)
    if sidecar.read_text(encoding="utf-8").strip() != manifest_hash:
        raise ValueError("Readiness manifest SHA-256 sidecar does not match")
    manifest = json.loads(readiness_manifest.read_text(encoding="utf-8"))
    if not manifest.get("ready_for_sft"):
        raise ValueError("Readiness manifest has not passed the SFT gate")

    requirements = manifest["readiness_requirements"]
    accepted_counts = manifest["accepted"]["by_split"]
    for split in ("train", "validation", "test"):
        if int(accepted_counts.get(split, 0)) < int(requirements[split]):
            raise ValueError(f"Split {split} is below its readiness requirement")

    dataset_path = Path(manifest["outputs"]["dataset_jsonl"])
    if not dataset_path.exists():
        raise ValueError(f"Frozen dataset is missing: {dataset_path}")
    dataset_hash = sha256_file(dataset_path)
    if dataset_hash != manifest["outputs"]["dataset_jsonl_sha256"]:
        raise ValueError("dataset.jsonl SHA-256 does not match its manifest")

    labels_path = Path(manifest["sources"]["labels_path"])
    if not labels_path.exists() or sha256_file(labels_path) != manifest["sources"]["labels_sha256"]:
        raise ValueError("Frozen labels source is missing or has changed")
    labels_hash = manifest["sources"]["labels_sha256"]

    samples = manifest["accepted"]["samples"]
    sample_manifest = {sample["sample_id"]: sample for sample in samples}
    if len(sample_manifest) != len(samples):
        raise ValueError("Readiness manifest contains duplicate sample IDs")
    rows = _jsonl(dataset_path)
    row_ids = [row.get("sample_id") for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("dataset.jsonl contains duplicate sample IDs")
    if set(row_ids) != set(sample_manifest):
        raise ValueError("dataset.jsonl and manifest sample sets differ")

    prepared: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    distributions: dict[str, Counter[str]] = {
        split: Counter() for split in prepared
    }
    compact_hashes: list[dict[str, str]] = []
    for row in rows:
        sample = sample_manifest[row["sample_id"]]
        split = row.get("split")
        if split not in prepared or split != sample["dataset_split"]:
            raise ValueError(f"Invalid split for {row['sample_id']}")
        action = row.get("target", {}).get("action")
        if action not in DECISION_LABELS or action != sample["label"]:
            raise ValueError(f"Invalid or mismatched target for {row['sample_id']}")
        if row.get("provenance", {}).get("labels_sha256") != labels_hash:
            raise ValueError(f"Labels provenance mismatch for {row['sample_id']}")

        compact_path = Path(sample["compact_path"])
        expected_compact_hash = sample["compact_sha256"]
        if row["provenance"].get("compact_sha256") != expected_compact_hash:
            raise ValueError(f"Compact provenance mismatch for {row['sample_id']}")
        if not compact_path.exists() or sha256_file(compact_path) != expected_compact_hash:
            raise ValueError(f"Compact source is missing or changed for {row['sample_id']}")
        bundle = CompactEvidenceBundle.model_validate_json(compact_path.read_bytes())
        decision = date.fromisoformat(row["input"]["decision_time"][:10])
        if (
            bundle.ticker != row["input"]["ticker"]
            or bundle.decision_time.isoformat() != row["input"]["decision_time"]
        ):
            raise ValueError(f"Compact identity mismatch for {row['sample_id']}")
        if _fact_payload(bundle) != row["input"]["facts"]:
            raise ValueError(f"Compact facts differ from dataset row for {row['sample_id']}")
        if any(fact.as_of > decision for fact in bundle.facts):
            raise ValueError(f"Future evidence found in {row['sample_id']}")

        record = {
            "sample_id": row["sample_id"],
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(row)},
            ],
            "completion": [{"role": "assistant", "content": action}],
            "metadata": {
                "split": split,
                "ticker": bundle.ticker,
                "decision_time": bundle.decision_time.isoformat(),
                "compact_sha256": expected_compact_hash,
            },
        }
        prepared[split].append(record)
        distributions[split][action] += 1
        compact_hashes.append({"sample_id": row["sample_id"], "sha256": expected_compact_hash})

    output_dir.mkdir(parents=True, exist_ok=False)
    outputs: dict[str, dict[str, Any]] = {}
    for split, split_rows in prepared.items():
        split_rows.sort(key=lambda item: item["sample_id"])
        path = output_dir / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in split_rows),
            encoding="utf-8",
        )
        outputs[split] = {"path": str(path), "sha256": sha256_file(path), "count": len(split_rows)}

    compact_hashes.sort(key=lambda item: item["sample_id"])
    aggregate = hashlib.sha256(
        json.dumps(compact_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    prepared_manifest = {
        "schema_version": 1,
        "preparation_version": SFT_PREP_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": "decision_only_five_class_classification",
        "labels": list(DECISION_LABELS),
        "source": {
            "readiness_manifest": str(readiness_manifest),
            "readiness_manifest_sha256": manifest_hash,
            "dataset_jsonl": str(dataset_path),
            "dataset_jsonl_sha256": dataset_hash,
            "labels_sha256": labels_hash,
            "compact_hashes_sha256": aggregate,
            "compact_count": len(compact_hashes),
        },
        "class_distribution": {
            split: {label: distributions[split][label] for label in DECISION_LABELS}
            for split in prepared
        },
        "outputs": outputs,
        "guardrails": [
            "Targets contain labels only; weighted returns and label maturity are "
            "excluded from prompts.",
            "Every compact byte hash and every fact row was revalidated before preparation.",
            "The frozen test file must not be loaded until training is complete.",
            "No thesis or citation reasoning supervision is present in this dataset.",
        ],
    }
    manifest_path = output_dir / "prepared_manifest.json"
    write_json_atomic(manifest_path, prepared_manifest)
    (output_dir / "prepared_manifest.sha256").write_text(sha256_file(manifest_path) + "\n")
    return manifest_path
