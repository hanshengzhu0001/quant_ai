from datetime import date

from quant_ai.evidence_builder import BuildConfig
from quant_ai.evidence_replay import config_for_date, select_test_dates


def test_selects_bounded_fold_test_dates() -> None:
    study = {
        "folds": [
            {
                "fold": 1,
                "test_dates": ["2024-08-01", "2024-08-08", "2024-08-15"],
            }
        ]
    }
    assert select_test_dates(study, fold=1, limit=2) == [
        date(2024, 8, 1),
        date(2024, 8, 8),
    ]


def test_config_date_uses_new_york_market_close_and_dst() -> None:
    template = BuildConfig(
        ticker="AAPL",
        cik="320193",
        decision_time="2025-01-10T16:00:00-05:00",
    )
    winter = config_for_date(template, date(2025, 1, 10))
    summer = config_for_date(template, date(2025, 7, 10))
    assert winter.decision_time.isoformat() == "2025-01-10T16:00:00-05:00"
    assert summer.decision_time.isoformat() == "2025-07-10T16:00:00-04:00"
