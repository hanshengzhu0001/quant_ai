import hashlib

import pytest

from quant_ai.earnings_evidence import extract_nvda_earnings
from quant_ai.evidence_builder import EvidenceBundle, EvidenceRecord
from quant_ai.evidence_extractor import compact_evidence

# Minimal fixture reproducing the table layout of SEC accession 1045810-23-000014.
TABLE = """<p>NVIDIA revenue and earnings for the fiscal quarter are reported below.</p>
<p>Q4 Fiscal 2023 Summary GAAP ($ in millions, except earnings per share)
Q4 FY23 Q3 FY23 Q4 FY22 Q/Q Y/Y
Revenue $6,051 $5,931 $7,643 Up 2% Down 21%
Gross margin 63.3 % 53.6 % 65.4 %
Operating income $1,257 $601 $2,970
Net income $1,414 $680 $3,003
Diluted earnings per share $0.57 $0.27 $1.18
Non-GAAP ($ in millions, except earnings per share)
Revenue $6,051 Net income $2,174 Diluted earnings per share $0.88
Fiscal 2023 Summary GAAP Revenue $26,974</p>"""


def record(tmp_path, payload=TABLE):
    raw = tmp_path / "exhibit.htm"
    raw.write_text(payload)
    return EvidenceRecord(
        evidence_id="sec.NVDA.earnings.release", entity_id="NVDA", modality="news",
        fact="NVIDIA revenue and earnings for the fiscal quarter are reported in this release.",
        published_at="2023-02-22T21:52:26Z", available_at="2023-02-22T21:52:26Z",
        fetched_at="2026-09-21T00:00:00Z", source="SEC EDGAR earnings exhibit",
        source_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581023000014/q4fy23pr.htm",
        vendor_record_id="earnings.release", raw_path=str(raw),
        payload_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
    )


def test_gaap_current_quarter_not_nongaap_prior_or_annual(tmp_path):
    r = record(tmp_path)
    facts = extract_nvda_earnings(r)
    assert [f.value for f in facts] == [6051, 63.3, 1257, 1414, 0.57]
    assert all(f.source_evidence_ids == [r.evidence_id] for f in facts)


@pytest.mark.parametrize("payload", [
    TABLE.replace("Q4 FY23", "Q3 FY23"),
    TABLE.replace("Net income $1,414", "Net income unknown"),
    TABLE.replace("63.3 %", "163.3 %"),
])
def test_ambiguous_or_incomplete_earnings_fail_closed(tmp_path, payload):
    with pytest.raises(ValueError):
        extract_nvda_earnings(record(tmp_path, payload))


def test_verified_release_resolves_gap_but_still_enforces_acceptance(tmp_path):
    exhibit = record(tmp_path)
    announcement = exhibit.model_copy(update={
        "evidence_id": "sec.NVDA.8-k.release", "modality": "fundamentals",
        "source": "SEC EDGAR",
    })
    data = dict(ticker="NVDA", decision_time="2023-02-23T16:00:00-05:00",
                generated_at="2026-09-21T00:00:00Z", records=[announcement, exhibit],
                filing_discovery_complete=True)
    compact = compact_evidence(EvidenceBundle(**data), "hash")
    assert not compact.event_coverage_blockers
    assert len([f for f in compact.facts if f.modality == "fundamentals"]) == 5
    data["decision_time"] = "2023-02-22T16:00:00-05:00"
    with pytest.raises(ValueError, match="post-cutoff"):
        EvidenceBundle(**data)


def test_raw_hash_tampering_is_rejected(tmp_path):
    r = record(tmp_path)
    (tmp_path / "exhibit.htm").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        extract_nvda_earnings(r)
