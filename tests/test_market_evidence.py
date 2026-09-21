from datetime import date

import pandas as pd

from quant_ai.market_evidence import download_market_snapshot


def test_market_snapshot_downloads_once_and_reuses_hash_checked_cache(tmp_path, monkeypatch):
    calls = []

    def download(*args, **kwargs):
        calls.append((args, kwargs))
        frame = pd.DataFrame(
            {
                "Open": [100.0], "High": [101.0], "Low": [99.0],
                "Close": [100.5], "Volume": [1000],
            },
            index=pd.to_datetime(["2024-01-02"]),
        )
        frame.index.name = "Date"
        return frame

    monkeypatch.setattr("yfinance.download", download)
    kwargs = {
        "ticker": "AAPL", "start": date(2023, 1, 1),
        "end": date(2025, 6, 2), "storage": tmp_path,
    }
    first, first_meta = download_market_snapshot(**kwargs)
    second, second_meta = download_market_snapshot(**kwargs)
    assert len(calls) == 1
    assert first_meta == second_meta
    assert first["Close"].tolist() == second["Close"].tolist()
