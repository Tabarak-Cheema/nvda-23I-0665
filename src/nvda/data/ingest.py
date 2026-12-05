"""
Ingestion: filter a multi-ticker Kaggle S&P500 file to NVDA only and normalize
columns to the instructor's schema (date,open,high,low,close,volume).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

CANONICAL_COLS = ["date", "open", "high", "low", "close", "volume"]


def extract_nvda(source_csv: Path, target_csv: Path, symbol: str = "NVDA") -> pd.DataFrame:
    """Load `source_csv`, filter to `symbol`, normalize, write `target_csv`.

    The Kaggle all_stocks_5yr.csv has columns date,open,high,low,close,volume,Name.
    """
    source_csv = Path(source_csv)
    target_csv = Path(target_csv)
    if not source_csv.exists():
        raise FileNotFoundError(f"Raw dataset not found: {source_csv}")

    df = pd.read_csv(source_csv)
    df.columns = [c.lower() for c in df.columns]

    symbol_col = next((c for c in ("name", "symbol", "ticker") if c in df.columns), None)
    if symbol_col is not None:
        df = df[df[symbol_col].astype(str).str.upper() == symbol.upper()].copy()

    missing = [c for c in CANONICAL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Source CSV missing required columns: {missing}")

    df = df[CANONICAL_COLS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype("Int64")

    df = df.dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date")
    df = df.reset_index(drop=True)

    target_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_csv, index=False)
    log.info("Wrote %s rows of %s to %s", len(df), symbol, target_csv)
    return df


def load_canonical(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if list(df.columns) != CANONICAL_COLS:
        df = df[CANONICAL_COLS]
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df.sort_values("date").reset_index(drop=True)
