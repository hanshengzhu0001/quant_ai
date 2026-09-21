import json

import pytest

from quant_ai import evidence_materializer as materializer
from quant_ai.provenance import write_json_atomic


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

    def extract(source):
        target = source.with_name("evidence_compact.json")
        target.write_text("{}")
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
