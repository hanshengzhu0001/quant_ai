from datetime import datetime

import pytest

from quant_ai.evidence import Evidence, select_evidence


def test_delayed_publication_is_not_visible_early():
    item = Evidence(
        evidence_id="news-1",
        ticker="AAPL",
        text="Earnings",
        source_url="https://example.org",
        published_at="2025-01-10T16:00:00-05:00",
        available_at="2025-01-10T21:05:00Z",
    )
    assert select_evidence([item], datetime.fromisoformat("2025-01-10T21:04:00+00:00")) == []
    assert select_evidence([item], item.available_at) == [item]
    with pytest.raises(ValueError, match="timezone"):
        select_evidence([item], datetime(2025, 1, 10))


def test_invalid_publication_order_is_rejected():
    with pytest.raises(ValueError, match="precedes"):
        Evidence(
            evidence_id="bad",
            ticker="AAPL",
            text="future",
            source_url="https://example.org",
            published_at="2025-01-11T00:00:00Z",
            available_at="2025-01-10T00:00:00Z",
        )
