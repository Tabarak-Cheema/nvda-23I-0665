"""Validator tests: clean passes, dirty rows surface the right issue codes."""
from __future__ import annotations

import pytest

from nvda.data.validate import validate_bars


def _codes(issues) -> set[str]:
    return {i.code for i in issues}


def test_clean_frame_yields_no_issues(clean_bars):
    assert validate_bars(clean_bars) == []


def test_negative_volume_detected(dirty_bars):
    assert "NEGATIVE_VOLUME" in _codes(validate_bars(dirty_bars))


def test_duplicate_date_detected(dirty_bars):
    assert "DUPLICATE_DATE" in _codes(validate_bars(dirty_bars))


def test_ohlc_bounds_violation_detected(dirty_bars):
    assert "OHLC_BOUNDS" in _codes(validate_bars(dirty_bars))


def test_non_positive_price_detected(dirty_bars):
    assert "NON_POSITIVE_PRICE" in _codes(validate_bars(dirty_bars))


@pytest.mark.parametrize("missing", ["open", "high", "low", "close", "volume", "date"])
def test_missing_required_column_detected(clean_bars, missing):
    df = clean_bars.drop(columns=[missing])
    assert "SCHEMA_MISSING_COLUMNS" in _codes(validate_bars(df))


def test_non_chronological_dates_detected(clean_bars):
    df = clean_bars.copy()
    # Swap two adjacent dates to break monotonicity.
    df.loc[100, "date"], df.loc[101, "date"] = df.loc[101, "date"], df.loc[100, "date"]
    assert "NON_CHRONOLOGICAL" in _codes(validate_bars(df))
