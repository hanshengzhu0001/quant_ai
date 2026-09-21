import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from quant_ai import sft_preparation


def test_prepare_labels_excludes_spy_and_extends_prices(tmp_path, monkeypatch):
    dates = pd.bdate_range("2023-01-02", "2025-06-01")

    def snapshot(ticker, **kwargs):
        rng = np.random.default_rng(sum(map(ord, ticker)))
        frame = pd.DataFrame(
            {"Date": dates, "Close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))}
        )
        return frame, {"payload_sha256": ticker.lower()}

    monkeypatch.setattr(sft_preparation, "download_market_snapshot", snapshot)
    path = sft_preparation.prepare_sft_labels(storage=tmp_path)
    labels = json.loads(path.read_text())
    source = json.loads((path.parent / "source.json").read_text())
    assert set(labels["thresholds_by_ticker"]) == {"AAPL", "MSFT", "NVDA"}
    assert source["end_exclusive"] == "2025-06-02"
    assert "SPY" in source["excluded"]


def test_prepare_labels_rejects_short_price_range(tmp_path):
    with pytest.raises(ValueError, match="2025-06-01"):
        sft_preparation.prepare_sft_labels(
            storage=tmp_path, end_exclusive=date(2025, 5, 1)
        )
