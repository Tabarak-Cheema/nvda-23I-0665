"""Population Stability Index (PSI) drift detector over the ret_1 distribution."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DriftResult:
    detected: bool
    statistic: float
    threshold: float
    n_reference: int
    n_recent: int
    method: str = "psi"


def _psi(reference: np.ndarray, recent: np.ndarray, buckets: int = 10) -> float:
    """PSI over quantile buckets defined by the reference distribution."""
    reference = reference[np.isfinite(reference)]
    recent = recent[np.isfinite(recent)]
    if reference.size == 0 or recent.size == 0:
        return 0.0

    # Quantile-based bucket edges from reference; clip-extend to catch out-of-range.
    quantiles = np.linspace(0.0, 1.0, buckets + 1)
    edges = np.quantile(reference, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if edges.size < 3:
        return 0.0

    ref_hist, _ = np.histogram(reference, bins=edges)
    rec_hist, _ = np.histogram(recent, bins=edges)
    ref_p = np.clip(ref_hist / ref_hist.sum(), 1e-6, None)
    rec_p = np.clip(rec_hist / rec_hist.sum(), 1e-6, None)
    return float(np.sum((rec_p - ref_p) * np.log(rec_p / ref_p)))


def detect(
    reference_bars: pd.DataFrame,
    recent_bars: pd.DataFrame,
    *,
    threshold: float,
    min_samples: int,
) -> DriftResult:
    """Compare recent close-to-close returns vs. reference returns using PSI."""
    ref_ret = reference_bars["close"].astype(float).pct_change().dropna().to_numpy()
    rec_ret = recent_bars["close"].astype(float).pct_change().dropna().to_numpy()

    if rec_ret.size < min_samples:
        return DriftResult(False, 0.0, threshold, ref_ret.size, rec_ret.size)

    psi = _psi(ref_ret, rec_ret)
    return DriftResult(psi >= threshold, psi, threshold, ref_ret.size, rec_ret.size)
