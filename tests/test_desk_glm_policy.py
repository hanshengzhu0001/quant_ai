import json
from pathlib import Path

import pandas as pd
import pytest

from quant_ai.course_glm import CourseProxyError
from quant_ai.desk_glm_policy import (
    collect,
    exposure_split,
    glm_weights,
    load_store,
    next_interval_returns,
)
from quant_ai.desk_manager import Proposal, allocation_prompt

FORWARD = Path("artifacts/model_desk/spy-model-desk-v1/glm/2026-12-04.json")


def frame():
    return pd.DataFrame(
        dict(
            trend=[0.5, 0.0, 0.5, 0.5],
            pullback=[0.0, 0.5, 0.5, 0.0],
            trend_net_63=[0.02, -0.01, 0.0, 0.02],
            pullback_net_63=[0.01, 0.03, 0.0, 0.01],
        ),
        index=["2020-01-03", "2020-01-10", "2020-01-17", "2020-01-24"],
    )


def test_split_is_exact_and_constant_gap_has_no_timing():
    split = exposure_split([0.1, 0.1, 0.1], [0.02, -0.01, 0.03])
    assert split["timing"] == pytest.approx(0)
    assert split["static"] == pytest.approx(0.004)
    split = exposure_split([0.1, -0.1], [0.02, -0.02])
    assert split["static"] == pytest.approx(0)
    assert split["timing"] == split["total"] == pytest.approx(0.004)


def test_collect_sends_no_dates_dedupes_and_resumes(tmp_path):
    sent = []

    def generate(prompt):
        sent.append(prompt)
        return Proposal(trend_weight_pct=60, cited_metric="trend_net_63", rationale="x")

    store = tmp_path / "r.jsonl"
    # Weeks 1 and 4 share an identical packet; week 3 is an agreement week.
    assert collect(frame(), generate, path=store) == 2
    assert all("2020" not in p for p in sent)
    assert collect(frame(), generate, path=store) == 0
    weights, status = glm_weights(frame(), load_store(store))
    assert weights.tolist() == [0.6, 0.6, 0.5, 0.6]
    assert status.tolist() == ["proposed", "proposed", "agreement", "proposed"]


def test_invalid_response_falls_back_but_transport_failure_halts(tmp_path):
    store = tmp_path / "r.jsonl"

    def bad(prompt):
        raise ValueError("schema")

    assert collect(frame(), bad, path=store, limit=1) == 1
    assert load_store(store).popitem()[1]["status"] == "error_fallback"

    def down(prompt):
        raise CourseProxyError("offline")

    with pytest.raises(CourseProxyError):
        collect(frame(), down, path=store)
    assert len(store.read_text().splitlines()) == 1
    with pytest.raises(ValueError, match="Missing GLM response"):
        glm_weights(frame(), load_store(store))


def test_interval_return_runs_open_after_decision_to_next_one():
    prices = pd.DataFrame(
        {"Date": ["2020-01-03", "2020-01-06", "2020-01-10", "2020-01-13"], "Open": [1, 100, 7, 110]}
    )
    targets = frame().iloc[:2]
    assert next_interval_returns(prices, targets).tolist()[0] == pytest.approx(0.1)


@pytest.mark.skipif(not FORWARD.exists(), reason="forward receipt not present")
def test_shared_prompt_matches_sealed_forward_receipt():
    receipt = json.loads(FORWARD.read_text())
    packet = json.loads(receipt["prompt"].rsplit("\n", 1)[1])
    assert allocation_prompt(packet) == receipt["prompt"]
