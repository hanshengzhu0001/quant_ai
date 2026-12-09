import pandas as pd

from quant_ai import live_paper as lp

FMP_TEXT = """Operator: Good afternoon and welcome to the Acme Widgets fourth quarter 2026 call.
Jane Roe: Thank you. Revenue grew 12% in 2026.
More detail on margins.
Operator: We will now begin the question-and-answer session. Our first question comes from Bob Smith with Big Bank.
Bob Smith: How durable is demand?
Jane Roe: Very durable.
"""


def test_compose_fmp_layout_and_masking():
    text = lp.compose_fmp(FMP_TEXT, "Acme Widgets Inc.", "ACME")
    assert text.startswith("PREPARED REMARKS:\n")
    pre, qa = text.split("\n\nQ&A:\n")
    assert "Revenue grew 12%" in pre and "More detail on margins." in pre
    assert qa.splitlines() == ["Q: How durable is demand?", "A: Very durable."]
    assert "Acme" not in text and "2026" not in text and "Jane Roe" not in text


def test_entry_is_first_close_after_read():
    et = "America/New_York"
    assert lp.session_close_after(pd.Timestamp("2026-12-08 10:00", tz=et)) == pd.Timestamp("2026-12-08")
    assert lp.session_close_after(pd.Timestamp("2026-12-08 16:30", tz=et)) == pd.Timestamp("2026-12-09")
    assert lp.session_close_after(pd.Timestamp("2026-12-11 17:00", tz=et)) == pd.Timestamp("2026-12-14")
