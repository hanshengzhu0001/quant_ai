from datetime import datetime, timezone

import pytest

from quant_ai.evidence_builder import (
    BuildConfig,
    EvidenceBundle,
    EvidenceRecord,
    html_to_text,
    page_update_after_cutoff,
    parse_fred_observations,
    select_sec_filings,
)

CUTOFF = datetime.fromisoformat("2025-01-10T16:00:00-05:00")


def test_select_sec_filings_keeps_latest_pre_cutoff_form() -> None:
    submissions = {
        "filings": {
            "recent": {
                "accessionNumber": ["future", "q3", "annual"],
                "filingDate": ["2025-02-01", "2024-08-02", "2024-11-01"],
                "acceptanceDateTime": [
                    "2025-02-01T12:00:00Z",
                    "2024-08-02T12:00:00Z",
                    "2024-11-01T12:00:00Z",
                ],
                "form": ["10-Q", "10-Q", "10-K"],
                "primaryDocument": ["future.htm", "q3.htm", "annual.htm"],
            }
        }
    }
    selected = select_sec_filings(submissions, CUTOFF, {"10-K", "10-Q"})
    assert {row["accessionNumber"] for row in selected} == {"q3", "annual"}


def test_fred_parser_rejects_post_cutoff_and_missing_values() -> None:
    metadata = {
        "fetched_at": "2026-09-16T00:00:00+00:00",
        "source_url": "https://api.stlouisfed.org/example",
        "payload_sha256": "abc",
        "raw_path": "/cache/abc.bin",
    }
    payload = {
        "observations": [
            {"date": "2024-12-01", "realtime_start": "2025-01-09", "value": "2.9"},
            {"date": "2025-01-01", "realtime_start": "2025-01-11", "value": "3.0"},
            {"date": "2024-11-01", "realtime_start": "2025-01-09", "value": "."},
        ]
    }
    records = parse_fred_observations(
        payload, series_id="CPIAUCSL", cutoff=CUTOFF, metadata=metadata
    )
    assert len(records) == 1
    assert records[0].value == 2.9
    assert records[0].available_at <= CUTOFF


def test_bundle_refuses_future_evidence() -> None:
    record = EvidenceRecord(
        evidence_id="future",
        entity_id="AAPL",
        modality="news",
        fact="Future fact",
        published_at="2025-01-11T00:00:00Z",
        available_at="2025-01-11T00:00:00Z",
        fetched_at=datetime.now(timezone.utc),
        source="test",
        source_url="https://example.com",
        vendor_record_id="future",
        payload_sha256="abc",
        raw_path="raw/abc",
    )
    with pytest.raises(ValueError, match="post-cutoff"):
        EvidenceBundle(
            ticker="AAPL",
            decision_time=CUTOFF,
            generated_at=datetime.now(timezone.utc),
            records=[record],
        )


def test_config_requires_timezone_and_normalizes_cik() -> None:
    config = BuildConfig(ticker="AAPL", cik="320193", decision_time=CUTOFF, fred_series=[])
    assert config.cik == "0000320193"
    with pytest.raises(ValueError, match="timezone"):
        BuildConfig(ticker="AAPL", cik="320193", decision_time="2025-01-10T16:00:00")


def test_html_to_text_removes_scripts_and_normalizes_space() -> None:
    assert html_to_text(b"<h1>Apple</h1><script>bad()</script><p>Services revenue</p>") == (
        "Apple Services revenue"
    )


def test_post_cutoff_page_update_is_detected() -> None:
    assert page_update_after_cutoff("Updated February 6, 2025", CUTOFF).isoformat() == (
        "2025-02-06"
    )
    assert page_update_after_cutoff("Updated August 5, 2024", CUTOFF) is None
