import json
import urllib.error

import pytest

from quant_ai import evidence_materializer as materializer
from quant_ai.provenance import sha256_file, write_json_atomic


def readiness(path):
    write_json_atomic(
        path,
        {
            "evidence_expansion_plan": {
                "dates": [
                    {
                        "ticker": ticker,
                        "decision_date": day,
                        "label_end_date": "2025-02-01",
                        "dataset_split": "train",
                    }
                    for ticker, day in (
                        ("AAPL", "2024-10-01"),
                        ("AAPL", "2024-10-02"),
                        ("SPY", "2024-10-01"),
                    )
                ]
            }
        },
    )
    return path


def test_materializer_reuses_snapshot_and_resumes(tmp_path, monkeypatch):
    snapshots, builds = [], []

    def snapshot(ticker, **kwargs):
        snapshots.append(ticker)
        return object(), {}

    def build(config, **kwargs):
        builds.append(config.decision_time.date().isoformat())
        run = tmp_path / ("run-" + builds[-1])
        run.mkdir()
        (run / "evidence.json").write_text("{}")
        return run

    def augment(source, **kwargs):
        target = source.with_name("evidence_with_market.json")
        target.write_text("{}")
        return target

    def extract(source, output=None):
        target = output or source.with_name("evidence_compact.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"extractor_version": materializer.EXTRACTOR_VERSION}))
        return target

    def audit(source):
        target = source.with_name("evidence_coverage.json")
        target.write_text(
            json.dumps(
                {"eligible_for_paid_prediction": True, "counts": {},
                 "blockers": [], "warnings": []}
            )
        )
        return target

    monkeypatch.setattr(materializer, "download_market_snapshot", snapshot)
    monkeypatch.setattr(materializer, "build_evidence", build)
    monkeypatch.setattr(materializer, "augment_market_file", augment)
    monkeypatch.setattr(materializer, "extract_file", extract)
    monkeypatch.setattr(materializer, "audit_file", audit)
    labels = readiness(tmp_path / "readiness.json")
    checkpoint = tmp_path / "checkpoint.json"
    args = {
        "readiness_path": labels,
        "storage": tmp_path,
        "checkpoint_path": checkpoint,
        "sec_user_agent": "quant-ai test@example.com",
        "fred_api_key": "key",
        "max_samples": 1,
    }
    materializer.materialize_evidence_queue(**args)
    materializer.materialize_evidence_queue(**args)
    report = json.loads(checkpoint.read_text())
    assert builds == ["2024-10-01", "2024-10-02"]
    assert snapshots == ["AAPL", "AAPL"]
    assert report["summary"] == {
        "total": 2, "eligible": 2, "blocked": 0, "failed": 0,
        "terminal_failed": 0, "pending": 0,
    }
    assert report["excluded_tickers"] == materializer.EXCLUDED_TICKERS
    key = "AAPL.2024-10-01"
    original = tmp_path / "run-2024-10-01" / "evidence_compact.json"
    original.write_text(json.dumps({"extractor_version": "compact-evidence-v3.2"}))
    report["results"][key]["compact_sha256"] = sha256_file(original)
    report["results"][key]["status"] = "blocked"
    report["extractor_version"] = "compact-evidence-v3.2"
    write_json_atomic(checkpoint, report)
    materializer.materialize_evidence_queue(**args)
    repaired = json.loads(checkpoint.read_text())
    assert repaired["results"][key]["status"] == "eligible"
    assert materializer.EXTRACTOR_VERSION in repaired["results"][key]["compact_path"]
    assert json.loads(original.read_text())["extractor_version"] == "compact-evidence-v3.2"
    assert len(builds) == 2  # repair did not download/rebuild evidence
    assert repaired["repair_history"][0]["status"] == "blocked"


def test_checkpoint_is_bound_to_readiness_hash(tmp_path):
    source = readiness(tmp_path / "readiness.json")
    checkpoint = tmp_path / "checkpoint.json"
    write_json_atomic(
        checkpoint,
        {
            "materializer_version": materializer.MATERIALIZER_VERSION,
            "readiness_sha256": "wrong",
        },
    )
    with pytest.raises(ValueError, match="different readiness"):
        materializer.materialize_evidence_queue(
            readiness_path=source, storage=tmp_path, checkpoint_path=checkpoint,
            sec_user_agent="quant-ai test@example.com", fred_api_key="key",
        )


def test_restore_original_inputs_after_kernel_restart(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text("{}")
    source = readiness(tmp_path / "readiness.json")
    data = json.loads(source.read_text())
    data.update(sources={"labels_path": str(labels), "labels_sha256": sha256_file(labels)},
                boundaries={"validation_end": "2025-01-22"})
    write_json_atomic(source, data)
    checkpoint = tmp_path / "checkpoint.json"
    write_json_atomic(checkpoint, materializer._new_manifest(source, materializer._queue(data)))
    restored = materializer.restore_materialization(checkpoint)
    assert restored["readiness_path"] == source
    assert restored["labels_path"] == labels
    assert restored["validation_end"].isoformat() == "2025-01-22"
    labels.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="labels were modified"):
        materializer.restore_materialization(checkpoint)


def test_bounded_batches_stop_when_queue_finishes(tmp_path, monkeypatch):
    calls = []
    path = tmp_path / "checkpoint.json"

    def run(**kwargs):
        calls.append(1)
        write_json_atomic(path, {"summary": {"pending": 0}})

    monkeypatch.setattr(materializer, "materialize_evidence_queue", run)
    materializer.run_materialization_batches(batches=5, checkpoint_path=path)
    assert len(calls) == 1


def test_transient_http_failure_gets_extended_retry_budget(tmp_path, monkeypatch):
    source = readiness(tmp_path / "readiness.json")
    data = json.loads(source.read_text())
    data["evidence_expansion_plan"]["dates"] = data["evidence_expansion_plan"]["dates"][:1]
    write_json_atomic(source, data)
    monkeypatch.setattr(materializer, "download_market_snapshot", lambda *a, **kw: (object(), {}))
    error = urllib.error.HTTPError("https://example.com", 502, "bad gateway", {}, None)
    monkeypatch.setattr(
        materializer, "build_evidence", lambda *a, **kw: (_ for _ in ()).throw(error)
    )
    checkpoint = tmp_path / "checkpoint.json"
    materializer.materialize_evidence_queue(
        readiness_path=source, storage=tmp_path, checkpoint_path=checkpoint,
        sec_user_agent="quant-ai test@example.com", fred_api_key="key", max_samples=1,
    )
    report = json.loads(checkpoint.read_text())
    failure = next(iter(report["results"].values()))
    assert failure["retryable"] is True
    assert failure["attempts"] == 1
    assert report["summary"]["terminal_failed"] == 0
    assert report["summary"]["pending"] == 1
