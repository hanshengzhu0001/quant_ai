import json

import numpy as np
import pandas as pd
import pytest

from quant_ai.call_study_v2 import (
    minimum_detectable_ic,
    parse,
    permutation_p,
    within_week_percentile,
)


def test_parse_accepts_probability_and_rejects_out_of_range():
    fields = dict(
        outperform_probability=55,
        guidance_vs_expectations=1,
        demand_trend=0,
        margin_trend=0,
        management_candor=1,
        analyst_concern=1,
        rationale="ok",
    )
    assert parse("x " + json.dumps(fields)).outperform_probability == 55
    with pytest.raises(ValueError):
        parse(json.dumps(dict(fields, outperform_probability=140)))


def test_within_week_percentile_removes_level_bias():
    d0 = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-12", "2026-01-13"])
    frame = pd.DataFrame(dict(d0=d0, p=[60, 70, 10, 20]))
    assert within_week_percentile(frame, "p").tolist() == [0.0, 0.5, 0.0, 0.5]


def test_permutation_detects_signal_and_not_noise():
    rng = np.random.default_rng(1)
    weeks = np.repeat(np.arange(20), 50)
    x = rng.normal(size=1000)
    assert permutation_p(x + rng.normal(size=1000), x, weeks, draws=200) < 0.01
    assert permutation_p(rng.normal(size=1000), x, weeks, draws=200) > 0.05


def test_minimum_detectable_ic():
    assert minimum_detectable_ic(2663) == pytest.approx(0.054, abs=0.001)
