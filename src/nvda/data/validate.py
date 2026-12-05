"""
Schema and business-rule validation per the instructor's data contract.
Returns a list of per-row issues; empty list means clean.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class ValidationIssue:
    index: int
    date: str | None
    code: str
    message: str


REQUIRED = ["date", "open", "high", "low", "close", "volume"]


def validate_bars(df: pd.DataFrame) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        issues.append(ValidationIssue(-1, None, "SCHEMA_MISSING_COLUMNS", f"missing: {missing}"))
        return issues

    seen: dict[str, int] = {}
    for idx, row in df.iterrows():
        date = row.get("date")
        try:
            pd.to_datetime(date)
        except (ValueError, TypeError):
            issues.append(ValidationIssue(idx, str(date), "INVALID_DATE", "unparseable date"))
            continue

        key = str(date)
        if key in seen:
            issues.append(ValidationIssue(idx, key, "DUPLICATE_DATE", f"duplicate of row {seen[key]}"))
        else:
            seen[key] = idx

        o, h, lo, c, v = row.get("open"), row.get("high"), row.get("low"), row.get("close"), row.get("volume")
        try:
            o, h, lo, c = float(o), float(h), float(lo), float(c)
        except (TypeError, ValueError):
            issues.append(ValidationIssue(idx, key, "INVALID_PRICE", "non-numeric OHLC"))
            continue

        if any(x <= 0 for x in (o, h, lo, c)):
            issues.append(ValidationIssue(idx, key, "NON_POSITIVE_PRICE", f"{o},{h},{lo},{c}"))
        if not (lo <= o <= h and lo <= c <= h):
            issues.append(ValidationIssue(idx, key, "OHLC_BOUNDS", "open/close outside [low, high]"))
        if lo > h:
            issues.append(ValidationIssue(idx, key, "OHLC_BOUNDS", "low > high"))

        try:
            vv = int(v)
            if vv < 0:
                issues.append(ValidationIssue(idx, key, "NEGATIVE_VOLUME", str(vv)))
        except (TypeError, ValueError):
            issues.append(ValidationIssue(idx, key, "INVALID_VOLUME", "non-integer volume"))

    dates = pd.to_datetime(df["date"], errors="coerce")
    if not dates.is_monotonic_increasing:
        issues.append(ValidationIssue(-1, None, "NON_CHRONOLOGICAL", "dates not strictly ascending"))

    return issues


def safe_rows(df: pd.DataFrame, issues: list[ValidationIssue]) -> pd.DataFrame:
    """Drop rows that have *per-row* issues; keep the rest."""
    bad = {i.index for i in issues if i.index >= 0}
    return df.drop(index=list(bad)).reset_index(drop=True) if bad else df.reset_index(drop=True)


def summarize(issues: list[ValidationIssue]) -> dict[str, Any]:
    by_code: dict[str, int] = {}
    for i in issues:
        by_code[i.code] = by_code.get(i.code, 0) + 1
    return {"total": len(issues), "by_code": by_code}
