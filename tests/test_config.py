from pathlib import Path

import pytest

from quant_ai.config import BaselineConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_baseline_config_loads_and_translates(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "baseline.yaml")
    translated = config.to_tradingagents(
        results_dir=tmp_path / "runs", cache_dir=tmp_path / "cache"
    )
    assert translated["max_debate_rounds"] == 1
    assert translated["data_vendors"]["core_stock_apis"] == "yfinance"


def test_duplicate_analysts_are_rejected() -> None:
    raw = load_config(ROOT / "configs" / "baseline.yaml").model_dump()
    raw["analysts"] = ["market", "market"]
    with pytest.raises(ValueError, match="unique"):
        BaselineConfig.model_validate(raw)
