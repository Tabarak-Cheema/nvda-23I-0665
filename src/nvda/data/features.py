"""
Feature engineering. Strictly past-only — every feature at row t uses only
information observable at or before t. Target at row t is the UP/DOWN label
for the *next* row (close[t+1] > close[t]); the last row has no target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RETURN_LAGS = (1, 2, 3, 5, 10)
ROLLING_WINDOWS = (5, 10, 20)
RSI_WINDOW = 14


def _rsi(close: pd.Series, window: int = RSI_WINDOW) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with engineered features (all strictly past-only)."""
    out = df.copy().sort_values("date").reset_index(drop=True)

    close = out["close"].astype(float)
    volume = out["volume"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    open_ = out["open"].astype(float)

    out["ret_1"] = close.pct_change(1)
    for lag in RETURN_LAGS:
        if lag == 1:
            continue
        out[f"ret_{lag}"] = close.pct_change(lag)

    for w in ROLLING_WINDOWS:
        out[f"ret1_mean_{w}"] = out["ret_1"].rolling(w).mean()
        out[f"ret1_std_{w}"] = out["ret_1"].rolling(w).std()
        out[f"close_sma_{w}"] = close.rolling(w).mean()
        out[f"close_over_sma_{w}"] = close / out[f"close_sma_{w}"] - 1.0
        out[f"vol_mean_{w}"] = volume.rolling(w).mean()
        out[f"vol_z_{w}"] = (volume - out[f"vol_mean_{w}"]) / volume.rolling(w).std()

    out["hl_range"] = (high - low) / close.replace(0, np.nan)
    out["oc_range"] = (close - open_) / open_.replace(0, np.nan)
    out["rsi_14"] = _rsi(close, RSI_WINDOW)

    next_close = close.shift(-1)
    out["target"] = (next_close > close).where(next_close.notna()).astype("Int64")
    return out


FEATURE_COLUMNS: list[str] = (
    [f"ret_{lag}" for lag in RETURN_LAGS]
    + [f"ret1_mean_{w}" for w in ROLLING_WINDOWS]
    + [f"ret1_std_{w}" for w in ROLLING_WINDOWS]
    + [f"close_over_sma_{w}" for w in ROLLING_WINDOWS]
    + [f"vol_z_{w}" for w in ROLLING_WINDOWS]
    + ["hl_range", "oc_range", "rsi_14"]
)


def xy_training_matrix(featured: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (X, y, dates) for rows that have both full features and a known target."""
    df = featured.dropna(subset=FEATURE_COLUMNS + ["target"]).reset_index(drop=True)
    X = df[FEATURE_COLUMNS].astype(float)
    y = df["target"].astype(int)
    dates = df["date"].astype(str)
    return X, y, dates


def x_latest(featured: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Return (X_latest_row, as_of_date) for the newest row with complete features.

    The target is unknown for this row by design.
    """
    df = featured.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    if df.empty:
        raise ValueError("No row with complete features")
    last = df.iloc[-1]
    X = pd.DataFrame([last[FEATURE_COLUMNS].values], columns=FEATURE_COLUMNS).astype(float)
    return X, str(last["date"])
