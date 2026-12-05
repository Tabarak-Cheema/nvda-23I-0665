"""Shared pytest fixtures for the NVDA MLOps test suite."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def _make_clean_frame(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    # Geometric random walk for close
    rets = rng.normal(loc=0.0005, scale=0.015, size=n)
    close = 150.0 * np.exp(np.cumsum(rets))
    open_ = close * (1.0 + rng.normal(0, 0.003, size=n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.004, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.004, size=n)))
    volume = rng.integers(1_000_000, 50_000_000, size=n).astype(np.int64)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    df["ret_1"] = df["close"].pct_change().fillna(0.0)
    return df


@pytest.fixture
def clean_bars() -> pd.DataFrame:
    """A plausible ~300-row NVDA-style OHLCV frame with no issues."""
    return _make_clean_frame()


@pytest.fixture
def dirty_bars(clean_bars: pd.DataFrame) -> pd.DataFrame:
    """A clean frame mutated to contain each validator-detectable fault."""
    df = clean_bars.copy()
    # Negative volume at row 10
    df.loc[10, "volume"] = -500
    # Duplicate date: row 20 copies the date of row 19
    df.loc[20, "date"] = df.loc[19, "date"]
    # OHLC bounds violation at row 30: high < low
    df.loc[30, "high"] = df.loc[30, "low"] - 1.0
    # Non-positive price at row 40
    df.loc[40, "close"] = 0.0
    return df


@pytest.fixture
def required_columns() -> list[str]:
    return list(REQUIRED_COLUMNS)
