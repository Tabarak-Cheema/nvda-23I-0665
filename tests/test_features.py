"""Feature-engineering tests: schema, target labelling, and no-leakage."""
from __future__ import annotations

import pandas as pd

from nvda.data.features import FEATURE_COLUMNS, build_features


def test_build_features_adds_all_feature_columns(clean_bars):
    featured = build_features(clean_bars)
    missing = set(FEATURE_COLUMNS) - set(featured.columns)
    assert not missing, f"missing feature columns: {missing}"


def test_last_target_is_na(clean_bars):
    featured = build_features(clean_bars)
    assert pd.isna(featured["target"].iloc[-1])


def test_non_last_targets_are_binary(clean_bars):
    featured = build_features(clean_bars)
    body = featured["target"].iloc[:-1].dropna()
    assert set(body.unique()).issubset({0, 1})


def test_features_do_not_peek_into_future(clean_bars):
    """Shuffling rows strictly after index k must not change features at k."""
    k = len(clean_bars) - 20
    base = build_features(clean_bars).iloc[:k][list(FEATURE_COLUMNS)].reset_index(drop=True)

    perturbed = clean_bars.copy()
    tail = perturbed.iloc[k:].sample(frac=1.0, random_state=0).reset_index(drop=True)
    # Preserve monotonic dates so validation-adjacent code paths still behave.
    tail["date"] = clean_bars.iloc[k:]["date"].values
    perturbed = pd.concat([perturbed.iloc[:k], tail], ignore_index=True)

    perturbed_feat = build_features(perturbed).iloc[:k][list(FEATURE_COLUMNS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(base, perturbed_feat, check_dtype=False)
