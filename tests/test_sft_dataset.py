import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from quant_ai.evidence_extractor import CompactEvidenceBundle, CompactFact
from quant_ai.provenance import sha256_file
from quant_ai.sft_dataset import DECISION_LABELS, validate_and_prepare_sft


def _fixture(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    labels = source / "labels.json"
    labels.write_text('{"frozen": true}\n')
    labels_hash = sha256_file(labels)
    samples, rows = [], []
    for index, split in enumerate(("train", "validation", "test")):
        decision = date(2024, 1, index + 2)
        ticker = ("AAPL", "MSFT", "NVDA")[index]
        sample_id = f"{ticker}.{decision.isoformat()}"
        compact = source / f"{sample_id}.json"
        bundle = CompactEvidenceBundle(
            ticker=ticker,
            decision_time=datetime.combine(decision, datetime.min.time(), tzinfo=timezone.utc),
            generated_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
            source_bundle_sha256="a" * 64,
            facts=[
                CompactFact(
                    fact_id="market.return_5d",
                    modality="market",
                    statement="Five-day return was positive.",
                    as_of=decision,
                    source_evidence_ids=["market.snapshot"],
                    value=1.0,
                    unit="percent",
                )
            ],
        )
        compact.write_text(bundle.model_dump_json())
        compact_hash = sha256_file(compact)
        action = DECISION_LABELS[index + 1]
        samples.append(
            {
                "sample_id": sample_id,
                "ticker": ticker,
                "decision_time": bundle.decision_time.isoformat(),
                "label_end_date": "2024-02-01",
                "dataset_split": split,
                "label": action,
                "weighted_signal": 1.25,
                "compact_path": str(compact),
                "compact_sha256": compact_hash,
            }
        )
        rows.append(
            {
                "sample_id": sample_id,
                "split": split,
                "input": {
                    "ticker": ticker,
                    "decision_time": bundle.decision_time.isoformat(),
                    "facts": [fact.model_dump(mode="json") for fact in bundle.facts],
                },
                "target": {
                    "action": action,
                    "label_end_date": "2024-02-01",
                    "weighted_signal": 1.25,
                },
                "provenance": {
                    "compact_sha256": compact_hash,
                    "labels_sha256": labels_hash,
                },
            }
        )
    dataset = source / "dataset.jsonl"
    dataset.write_text("".join(json.dumps(row, default=str) + "\n" for row in rows))
    manifest = {
        "ready_for_sft": True,
        "readiness_requirements": {"train": 1, "validation": 1, "test": 1},
        "sources": {"labels_path": str(labels), "labels_sha256": labels_hash},
        "accepted": {
            "by_split": {"train": 1, "validation": 1, "test": 1},
            "samples": samples,
        },
        "outputs": {
            "dataset_jsonl": str(dataset),
            "dataset_jsonl_sha256": sha256_file(dataset),
        },
    }
    manifest_path = source / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    (source / "manifest.sha256").write_text(sha256_file(manifest_path) + "\n")
    return manifest_path


def test_prepare_revalidates_and_removes_future_targets(tmp_path):
    manifest = _fixture(tmp_path)
    prepared = validate_and_prepare_sft(
        readiness_manifest=manifest, output_dir=tmp_path / "prepared"
    )
    result = json.loads(prepared.read_text())
    assert result["source"]["compact_count"] == 3
    assert result["outputs"]["test"]["count"] == 1
    train_text = Path(result["outputs"]["train"]["path"]).read_text()
    assert "weighted_signal" not in train_text
    assert "label_end_date" not in train_text
    assert '"completion": [{"role": "assistant", "content": "SELL"}]' in train_text


def test_prepare_rejects_mutated_compact(tmp_path):
    manifest_path = _fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    Path(manifest["accepted"]["samples"][0]["compact_path"]).write_text("{}")
    with pytest.raises(ValueError, match="missing or changed"):
        validate_and_prepare_sft(
            readiness_manifest=manifest_path, output_dir=tmp_path / "prepared"
        )


def test_prepare_refuses_unready_manifest(tmp_path):
    manifest_path = _fixture(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["ready_for_sft"] = False
    manifest_path.write_text(json.dumps(manifest))
    manifest_path.with_name("manifest.sha256").write_text(sha256_file(manifest_path) + "\n")
    with pytest.raises(ValueError, match="has not passed"):
        validate_and_prepare_sft(
            readiness_manifest=manifest_path, output_dir=tmp_path / "prepared"
        )
