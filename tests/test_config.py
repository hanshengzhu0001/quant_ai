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


def test_strict_historical_mode_rejects_current_only_analysts() -> None:
    config = load_config(ROOT / "configs" / "baseline.yaml")
    strict = config.model_copy(
        update={"data": config.data.model_copy(update={"historical_mode": "strict"})}
    )
    with pytest.raises(ValueError, match="fundamentals, news, social"):
        strict.assert_historical_safety()


def test_market_only_strict_config_is_allowed() -> None:
    config = load_config(ROOT / "configs" / "colab_gemini_market_strict.yaml")
    config.assert_historical_safety()
