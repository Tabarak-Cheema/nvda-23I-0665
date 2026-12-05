"""Inference helpers on top of the file-based registry."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nvda.config import get_settings
from nvda.model.registry import ModelMetadata, Registry


@dataclass
class PredictionResult:
    probability_up: float
    direction: str
    model_version: str
    model_sha256: str
    trained_through: str


def predict_latest(featured: pd.DataFrame) -> PredictionResult | None:
    """Predict next-session direction from the latest fully-featured row."""
    from nvda.data.features import x_latest

    settings = get_settings()
    registry = Registry(settings.models_path)
    model, meta = registry.current()
    if model is None or meta is None:
        return None

    X, _as_of = x_latest(featured)
    missing = [c for c in meta.feature_columns if c not in X.columns]
    if missing:
        raise ValueError(f"Feature mismatch; missing {missing}")
    X = X[meta.feature_columns]  # enforce ordering
    prob = float(model.predict_proba(X)[0, 1])
    return PredictionResult(
        probability_up=prob,
        direction="UP" if prob > 0.5 else "DOWN",
        model_version=meta.version,
        model_sha256=meta.model_sha256,
        trained_through=meta.trained_through,
    )


def current_metadata() -> ModelMetadata | None:
    registry = Registry(get_settings().models_path)
    _m, meta = registry.current()
    return meta
