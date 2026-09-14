import pytest

from quant_ai.baseline import validate_inputs


def test_validate_inputs_normalizes_ticker() -> None:
    ticker, decision_date = validate_inputs(" aapl ", "2025-01-10")
    assert ticker == "AAPL"
    assert decision_date.isoformat() == "2025-01-10"


@pytest.mark.parametrize("ticker", ["../secret", "AAPL/../../x", "", "AAPL;rm"])
def test_validate_inputs_rejects_unsafe_ticker(ticker: str) -> None:
    with pytest.raises(ValueError):
        validate_inputs(ticker, "2025-01-10")


def test_validate_inputs_rejects_future_date() -> None:
    with pytest.raises(ValueError, match="future"):
        validate_inputs("AAPL", "2999-01-01")
