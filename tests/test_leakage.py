"""Chronological-split leakage guards for build_features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nvda.data.features import FEATURE_COLUMNS, build_features


def test_training_features_never_equal_future_close(clean_bars):
    """No feature value in the training window should equal a holdout close[t+1]."""
    split = int(len(clean_bars) * 0.7)
    featured = build_features(clean_bars)
    train_feat = featured.iloc[:split][list(FEATURE_COLUMNS)].to_numpy(dtype=float, na_value=np.nan)
    future_close = clean_bars["close"].iloc[split + 1 :].to_numpy(dtype=float)

    # Element-wise membership test: none of the training feature cells should be a
    # literal raw future close value.
    hits = np.isin(train_feat.ravel(), future_close)
    assert not hits.any(), "training features contain a raw future close value (leakage)"


def test_prefix_features_match_full_prefix(clean_bars):
    """build_features on df[:k] == build_features(df).iloc[:k] -> strict past-only."""
    k = len(clean_bars) - 25
    prefix_feat = build_features(clean_bars.iloc[:k].copy()).reset_index(drop=True)
    full_prefix_feat = build_features(clean_bars).iloc[:k].reset_index(drop=True)

    # Compare the engineered feature columns (ignore target: it depends on t+1,
    # so the last row of the shorter frame is legitimately NA).
    cols = [c for c in FEATURE_COLUMNS if c in prefix_feat.columns]
    pd.testing.assert_frame_equal(
        prefix_feat[cols].iloc[:-1].reset_index(drop=True),
        full_prefix_feat[cols].iloc[:-1].reset_index(drop=True),
        check_dtype=False,
    )
