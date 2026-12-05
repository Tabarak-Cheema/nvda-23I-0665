"""Canonical hashing per the integration contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Lowercase hex sha256 of the given file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_bars_sha256(bars: list[dict[str, Any]]) -> str:
    """
    Canonical input: JSON array of received bars sorted by date (stable for
    duplicates), recursively sorted keys, UTF-8, compact separators, no NaN.
    Matches the reference json.dumps call in the integration contract.
    """
    sorted_bars = sorted(bars, key=lambda b: b.get("date", ""))
    payload = json.dumps(
        sorted_bars,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
