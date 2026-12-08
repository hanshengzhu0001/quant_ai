import json

import numpy as np
import pandas as pd
import pytest

from quant_ai.call_study import anonymize, clustered_ols, parse_read, reaction_day, window_returns


def test_reaction_day_uses_eastern_close():
    # 20:30 UTC on a Tuesday in summer is 16:30 ET: after the close, so Wednesday.
    assert reaction_day("2025-07-15", "20:30:00") == pd.Timestamp("2025-07-16")
    # 12:00 UTC is 08:00 ET: before the close, same session.
    assert reaction_day("2025-07-15", "12:00:00") == pd.Timestamp("2025-07-15")
    # Saturday call goes to Monday.
    assert reaction_day("2025-07-19", "15:00:00") == pd.Timestamp("2025-07-21")


def test_window_returns_start_after_reaction_day():
    idx = pd.bdate_range("2025-01-01", periods=25)
    stock = pd.Series(0.0, index=idx)
    spy = pd.Series(0.0, index=idx)
    stock.iloc[2] = 0.10  # reaction day d0
    stock.iloc[3] = 0.05  # first day of the target window
    out = window_returns(stock, spy, idx[2])
    assert out["reaction"] == pytest.approx(0.10)
    assert out["target_20"] == pytest.approx(0.05)
    assert "target_60" not in out


def test_anonymize_masks_names_and_years():
    text = anonymize(
        "Acme Widgets grew in 2025; Jane Roe said acme widgets", {"Acme Widgets", "Jane Roe"}
    )
    assert text == "[NAME] grew in [YEAR]; [NAME] said [NAME]"


def test_parse_read_takes_trailing_json_and_clips_rationale():
    fields = dict(
        guidance_change=1,
        demand_outlook=0,
        margin_outlook=0,
        management_confidence=1,
        analyst_tone=0,
        qa_evasiveness=0,
        expected_relative_return_20d=-1,
        rationale="r" * 1500,
    )
    reply = 'thinking {"x": 1} done ' + json.dumps(fields)
    read = parse_read(reply)
    assert read.expected_relative_return_20d == -1 and len(read.rationale) == 1000
    with pytest.raises(ValueError):
        parse_read('{"expected_relative_return_20d": 5, "rationale": "x"}')


def test_clustered_ols_recovers_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = 0.5 * x + rng.normal(scale=0.1, size=400)
    beta, t = clustered_ols(y, x[:, None], np.repeat(np.arange(40), 10))
    assert beta[1] == pytest.approx(0.5, abs=0.02) and t[1] > 20
