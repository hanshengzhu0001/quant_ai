from quant_ai.audit import audit_manifest


def test_audit_rejects_current_sources_and_price_conflict() -> None:
    report = audit_manifest(
        {
            "created_at": "2026-09-15T13:57:00+00:00",
            "run_id": "sample",
            "status": "succeeded",
            "request": {"decision_date": "2025-01-10"},
            "experiment": {"analysts": ["market", "social", "news", "fundamentals"]},
            "state": {
                "market_report": "AAPL closed at $235.14 on 2025-01-10.",
                "sentiment_report": "Retail discussed AAPL at $316 during 2026.",
            },
        }
    )
    assert report["valid_for_historical_evaluation"] is False
    codes = {finding["code"] for finding in report["findings"]}
    assert "CURRENT_ONLY_SOURCES_IN_HISTORICAL_RUN" in codes
    assert "CROSS_REPORT_PRICE_CONFLICT" in codes


def test_market_only_historical_run_has_no_critical_findings() -> None:
    report = audit_manifest(
        {
            "created_at": "2026-09-15T13:57:00+00:00",
            "run_id": "sample",
            "status": "succeeded",
            "request": {"decision_date": "2025-01-10"},
            "experiment": {"analysts": ["market"]},
            "state": {"market_report": "AAPL closed at $235.14 on 2025-01-10."},
        }
    )
    assert report["valid_for_historical_evaluation"] is True


def test_market_only_run_rejects_invented_fundamentals_and_options() -> None:
    report = audit_manifest(
        {
            "created_at": "2026-09-15T13:57:00+00:00",
            "run_id": "sample",
            "status": "succeeded",
            "request": {"decision_date": "2025-01-10"},
            "experiment": {"analysts": ["market"]},
            "state": {
                "market_report": "AAPL closed at $235.14 on 2025-01-10.",
                "investment_plan": (
                    "Services margins face DOJ antitrust risk. Write covered calls."
                ),
                "final_trade_decision": "Hold due to iPhone earnings risk.",
            },
        }
    )
    assert report["valid_for_historical_evaluation"] is False
    codes = {finding["code"] for finding in report["findings"]}
    assert "UNGROUNDED_MODALITY_CLAIMS" in codes
    assert "ACTION_OUTSIDE_DECLARED_SPACE" in codes


def test_failed_run_is_never_valid_for_evaluation() -> None:
    report = audit_manifest(
        {
            "created_at": "2026-09-15T13:57:00+00:00",
            "run_id": "failed-sample",
            "status": "failed",
            "request": {"decision_date": "2025-01-10"},
            "experiment": {"analysts": ["market"]},
            "state": None,
        }
    )
    assert report["valid_for_historical_evaluation"] is False
    assert report["findings"][0]["code"] == "RUN_NOT_SUCCEEDED"
