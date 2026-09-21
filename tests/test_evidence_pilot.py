import json

from quant_ai import evidence_pilot


def test_pilot_checkpoints_reuses_and_bounds_requests(tmp_path, monkeypatch):
    calls = []

    def build(config, **kwargs):
        calls.append(config.ticker)
        path = tmp_path / f"run{len(calls)}"
        path.mkdir()
        (path / "evidence.json").write_text("{}")
        return path

    def extract(path):
        output = path.parent / "evidence_compact.json"
        output.write_text(json.dumps({"facts": []}))
        return output

    def audit(path):
        output = path.parent / "coverage.json"
        output.write_text(
            json.dumps(
                {
                    "eligible_for_paid_prediction": False,
                    "counts": {},
                    "blockers": ["missing"],
                    "warnings": [],
                }
            )
        )
        return output

    monkeypatch.setattr(evidence_pilot, "build_evidence", build)
    monkeypatch.setattr(evidence_pilot, "augment_market_file", lambda path, **kw: path)
    monkeypatch.setattr(evidence_pilot, "extract_file", extract)
    monkeypatch.setattr(evidence_pilot, "audit_file", audit)
    path = tmp_path / "pilot.json"
    args = dict(
        storage=tmp_path,
        sec_user_agent="test test@example.org",
        fred_api_key="fixture",
        manifest_path=path,
        max_dates=1,
    )
    evidence_pilot.run_pilot(**args)
    assert len(calls) == 1
    evidence_pilot.run_pilot(**args)
    assert len(calls) == 2  # advances to the next date, does not repeat first date
    assert json.loads(path.read_text())["summary"]["blocked"] == 2
