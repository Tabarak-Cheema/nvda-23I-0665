"""Model Registry lifecycle: save, promote, replace, graceful fallback."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

registry_mod = pytest.importorskip(
    "nvda.model.registry",
    reason="Model registry module not available yet",
)
Registry = registry_mod.Registry
ModelMetadata = registry_mod.ModelMetadata


class _DummyModel:
    """A trivial pickle-able stand-in for a trained estimator."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def predict(self, x):  # pragma: no cover - not exercised here
        return [0] * len(x)


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "models")


def _meta(tag: str) -> ModelMetadata:
    return ModelMetadata(
        version=f"nvda-test-{tag}-{datetime.now(timezone.utc).strftime('%H%M%S%f')}",
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        trained_through="2026-12-01",
        data_sha256="0" * 64,
        model_sha256="",
        metrics={"accuracy": 0.55, "brier": 0.25, "balanced_accuracy": 0.52},
        feature_columns=["f0", "f1"],
        params={"tag": tag},
    )


def test_candidate_saved_but_not_current(registry):
    meta = _meta("a")
    version = registry.save_candidate(_DummyModel("a"), meta)
    assert isinstance(version, str) and version == meta.version
    assert version in registry.list_versions()
    model, current_meta = registry.current()
    assert model is None and current_meta is None


def test_promote_sets_current(registry):
    meta = _meta("a")
    version = registry.save_candidate(_DummyModel("a"), meta)
    registry.promote(version)
    model, current_meta = registry.current()
    assert model is not None
    assert current_meta is not None
    assert current_meta.version == version
    assert current_meta.params.get("tag") == "a"


def test_second_promotion_replaces_first(registry):
    m1 = _meta("a")
    v1 = registry.save_candidate(_DummyModel("a"), m1)
    registry.promote(v1)

    m2 = _meta("b")
    v2 = registry.save_candidate(_DummyModel("b"), m2)
    registry.promote(v2)

    _, current_meta = registry.current()
    assert current_meta.version == v2
    assert current_meta.params.get("tag") == "b"


def test_current_returns_none_when_artifact_missing(registry, tmp_path):
    meta = _meta("a")
    version = registry.save_candidate(_DummyModel("a"), meta)
    registry.promote(version)
    # Blow away the model.joblib to simulate on-disk loss.
    (tmp_path / "models" / version / "model.joblib").unlink()
    model, current_meta = registry.current()
    assert model is None and current_meta is None
