import hashlib
import json
from datetime import date

import pytest

from quant_ai.evidence_extractor import CompactEvidenceBundle, CompactFact
from quant_ai.provenance import sha256_file, write_json_atomic
from quant_ai.trading_r1_labels import LABEL_VERSION
from quant_ai.training_dataset import build_training_dataset, choose_validation_end


def _fact(fact_id, modality, as_of):
    return CompactFact(
        fact_id=fact_id,
        modality=modality,
        statement="point-in-time fact",
        as_of=as_of,
        source_evidence_ids=[f"raw.{fact_id}"],
    )


def _compact(root, day, *, ticker="AAPL", future=False, extractor="compact-evidence-v3.3"):
    facts = [_fact(f"market.metric{i}", "market", day) for i in range(8)] + [
        _fact("market.close_50_sma.latest", "market", day),
        _fact("fundamentals.iphone_revenue.fy2024", "fundamentals", "2024-09-01"),
        _fact("fundamentals.services_revenue.fy2024", "fundamentals", "2024-09-01"),
        _fact("fundamentals.services_margin.fy2024", "fundamentals", "2024-09-01"),
        _fact("fundamentals.china.fy2024", "fundamentals", "2024-09-01"),
        *[_fact(f"macro.metric{i}", "macro", day) for i in range(4)],
        _fact("news.apple", "news", day),
    ]
    if future:
        facts.append(_fact("news.future", "news", "2026-01-01"))
    bundle = CompactEvidenceBundle(
        extractor_version=extractor,
        ticker=ticker,
        decision_time=f"{day}T16:00:00-04:00",
        generated_at=f"{day}T21:00:00Z",
        source_bundle_sha256="source",
        facts=facts,
        filing_discovery_complete=True,
    )
    path = root / f"{day}_{ticker}" / "evidence_compact.json"
    write_json_atomic(path, bundle.model_dump(mode="json"))
    return path


def _labels(path, records):
    payload = {
        "label_version": LABEL_VERSION,
        "train_end": "2024-10-30",
        "source_sha256": "prices",
        "records": records,
    }
    write_json_atomic(path, payload)
    return path


def _row(day, maturity, split, label="BUY", ticker="AAPL"):
    return {
        "ticker": ticker,
        "decision_date": day,
        "label_end_date": maturity,
        "split": split,
        "weighted_signal": 1.0,
        "label": label,
    }


def test_builds_strict_three_split_dataset_and_hashes(tmp_path):
    evidence = tmp_path / "evidence"
    _compact(evidence, "2024-10-01")
    _compact(evidence, "2024-11-01")
    _compact(evidence, "2025-01-02")
    labels = _labels(
        tmp_path / "labels.json",
        [
            _row("2024-10-01", "2024-10-22", "train"),
            _row("2024-11-01", "2024-11-22", "test", "HOLD"),
            _row("2024-12-20", "2025-01-10", "test", "SELL"),
            _row("2025-01-02", "2025-01-23", "test", "STRONG_BUY"),
            _row("2025-02-01", None, "test", None),
        ],
    )

    manifest_path = build_training_dataset(
        labels_path=labels,
        evidence_root=evidence,
        output_dir=tmp_path / "dataset",
        validation_end=date(2024, 12, 31),
        target_train=1,
        target_validation=1,
        target_test=1,
    )
    manifest = json.loads(manifest_path.read_text())

    assert manifest["ready_for_sft"] is True
    assert manifest["accepted"]["by_split"] == {"train": 1, "validation": 1, "test": 1}
    assert manifest["rejected"]["counts"]["validation_crosses_test_boundary"] == 1
    assert manifest["rejected"]["counts"]["label_unavailable_or_unmatured"] == 1
    assert manifest["mature_label_capacity"]["gate_feasible_with_current_labels"] == {
        "train": True,
        "validation": True,
        "test": True,
    }
    dataset = (manifest_path.parent / "dataset.jsonl").read_text().splitlines()
    assert len(dataset) == 3
    assert all("target" in json.loads(line) for line in dataset)
    assert manifest["outputs"]["dataset_jsonl_sha256"] == sha256_file(
        manifest_path.parent / "dataset.jsonl"
    )
    assert (manifest_path.parent / "manifest.sha256").read_text().strip() == sha256_file(
        manifest_path
    )
    with pytest.raises(FileExistsError, match="overwrite"):
        build_training_dataset(
            labels_path=labels,
            evidence_root=evidence,
            output_dir=manifest_path.parent,
            validation_end=date(2024, 12, 31),
        )


def test_rejects_future_legacy_and_ambiguous_compacts(tmp_path):
    evidence = tmp_path / "evidence"
    _compact(evidence, "2024-10-01", future=True)
    _compact(evidence, "2024-11-01", extractor="compact-evidence-v2")
    first = _compact(evidence, "2025-01-02")
    duplicate = evidence / "duplicate" / "evidence_compact.json"
    duplicate.parent.mkdir(parents=True)
    payload = json.loads(first.read_text())
    payload["facts"][0]["statement"] = "different current compact"
    write_json_atomic(duplicate, payload)
    labels = _labels(
        tmp_path / "labels.json",
        [
            _row("2024-10-01", "2024-10-22", "train"),
            _row("2024-11-01", "2024-11-22", "test"),
            _row("2025-01-02", "2025-01-23", "test"),
            _row("2024-09-02", "2024-09-23", "train", ticker="MSFT"),
        ],
    )

    manifest_path = build_training_dataset(
        labels_path=labels,
        evidence_root=evidence,
        output_dir=tmp_path / "dataset",
        validation_end=date(2024, 12, 31),
        target_train=2,
        target_validation=1,
        target_test=1,
    )
    report = json.loads(manifest_path.read_text())

    assert report["ready_for_sft"] is False
    assert report["rejected"]["counts"] == {
        "future_evidence": 1,
        "missing_current_compact": 2,
        "ambiguous_current_compacts": 1,
    }
    assert report["evidence_expansion_plan"]["dates"] == [
        {
            "ticker": "AAPL",
            "decision_date": "2024-11-01",
            "label_end_date": "2024-11-22",
            "dataset_split": "validation",
        },
    ]
    assert report["evidence_expansion_plan"]["unsupported_label_rows_by_ticker"] == {"MSFT": 1}
    assert report["collection_capability"]["ready_for_queue_execution"] is False


def test_label_file_hash_is_part_of_every_sample(tmp_path):
    evidence = tmp_path / "evidence"
    _compact(evidence, "2024-10-01")
    labels = _labels(
        tmp_path / "labels.json",
        [_row("2024-10-01", "2024-10-22", "train")],
    )
    expected = hashlib.sha256(labels.read_bytes()).hexdigest()

    manifest = build_training_dataset(
        labels_path=labels,
        evidence_root=evidence,
        output_dir=tmp_path / "dataset",
        validation_end=date(2024, 12, 31),
        target_train=1,
        target_validation=0,
        target_test=0,
    )
    row = json.loads((manifest.parent / "dataset.jsonl").read_text())
    assert row["provenance"]["labels_sha256"] == expected


def test_validation_boundary_is_selected_from_mature_capacity():
    labels = {
        "train_end": "2024-10-30",
        "records": [
            _row("2024-11-01", "2024-11-22", "test"),
            _row("2024-11-08", "2024-11-29", "test"),
            _row("2024-12-02", "2024-12-23", "test"),
            _row("2025-01-02", "2025-01-23", "test"),
        ],
    }
    assert choose_validation_end(
        labels, target_validation=2, target_test=2
    ) == date(2024, 11, 29)
    with pytest.raises(ValueError, match="No validation boundary"):
        choose_validation_end(labels, target_validation=3, target_test=2)
