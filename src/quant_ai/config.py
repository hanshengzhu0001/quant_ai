from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    deep_model: str
    quick_model: str
    temperature: float | None = None
    max_retries: int = Field(default=3, ge=0, le=20)


class WorkflowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_debate_rounds: int = Field(default=1, ge=0, le=10)
    max_risk_rounds: int = Field(default=1, ge=0, le=10)
    checkpoint_enabled: bool = True
    output_language: str = "Chinese"


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stock_vendor: str = "yfinance"
    technical_vendor: str = "yfinance"
    fundamental_vendor: str = "yfinance"
    news_vendor: str = "yfinance"
    macro_vendor: str = "fred"
    historical_mode: Literal["strict", "smoke"] = "strict"
    historical_mode: Literal["strict", "smoke"] = "strict"


class BaselineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_name: str
    analysts: list[Literal["market", "social", "news", "fundamentals"]]
    llm: LLMConfig
    workflow: WorkflowConfig
    data: DataConfig

    @field_validator("analysts")
    @classmethod
    def analysts_are_unique(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one analyst is required")
        if len(value) != len(set(value)):
            raise ValueError("analysts must be unique")
        return value

    def to_tradingagents(self, *, results_dir: Path, cache_dir: Path) -> dict:
        """Translate our validated experiment config to the upstream API."""
        return {
            "llm_provider": self.llm.provider,
            "deep_think_llm": self.llm.deep_model,
            "quick_think_llm": self.llm.quick_model,
            "temperature": self.llm.temperature,
            "llm_max_retries": self.llm.max_retries,
            "max_debate_rounds": self.workflow.max_debate_rounds,
            "max_risk_discuss_rounds": self.workflow.max_risk_rounds,
            "checkpoint_enabled": self.workflow.checkpoint_enabled,
            "output_language": self.workflow.output_language,
            "results_dir": str(results_dir),
            "data_cache_dir": str(cache_dir),
            "data_vendors": {
                "core_stock_apis": self.data.stock_vendor,
                "technical_indicators": self.data.technical_vendor,
                "fundamental_data": self.data.fundamental_vendor,
                "news_data": self.data.news_vendor,
                "macro_data": self.data.macro_vendor,
            },
        }

    def assert_historical_safety(self) -> None:
        """Reject analyst inputs that cannot satisfy point-in-time semantics yet."""
        if self.data.historical_mode != "strict":
            return
        unsafe = sorted(set(self.analysts) & {"social", "news", "fundamentals"})
        if unsafe:
            joined = ", ".join(unsafe)
            raise ValueError(
                "strict historical mode currently supports only the market analyst; "
                f"current-only or insufficiently timestamped analysts requested: {joined}"
            )


def load_config(path: str | Path) -> BaselineConfig:
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return BaselineConfig.model_validate(raw)
