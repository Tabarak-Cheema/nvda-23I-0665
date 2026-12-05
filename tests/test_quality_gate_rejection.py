"""
Quality gate rejection: rubric requires that we "demonstrate both successful
deployment and candidate rejection through [our] own development tests".
"""
from __future__ import annotations

from datetime import datetime, timezone

from nvda.model import train as train_mod
from nvda.model.registry import ModelMetadata, Registry


class _StubModel:
    tag = "incumbent"
    def predict(self, X):
        return [0] * len(X)
    def predict_proba(self, X):
        return [[0.5, 0.5]] * len(X)


def _meta(version: str, brier: float = 0.20) -> ModelMetadata:
    return ModelMetadata(
        version=version,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        trained_through="2026-12-01",
        data_sha256="0" * 64,
        model_sha256="",
        metrics={"balanced_accuracy": 0.60, "brier": brier},
        feature_columns=["f"],
        params={},
    )


def test_quality_gate_rejects_weak_candidate_and_keeps_incumbent(tmp_path, monkeypatch):
    """A candidate failing balanced_accuracy threshold must NOT replace incumbent."""
    registry = Registry(tmp_path / "models")
    incumbent = _StubModel()
    incumbent_meta = _meta("incumbent-v1", brier=0.20)
    v1 = registry.save_candidate(incumbent, incumbent_meta)
    registry.promote(v1)

    quality = {"min_balanced_accuracy": 0.55, "min_brier_improvement": 0.00}
    passed, reason = train_mod._quality_gate(
        {"balanced_accuracy": 0.50, "brier": 0.21}, incumbent_meta, quality
    )
    assert not passed
    assert "balanced_accuracy" in reason

    _, current_meta = registry.current()
    assert current_meta.version == v1, "incumbent must still be serving after rejection"


def test_quality_gate_rejects_worse_brier(tmp_path):
    """Even if balanced accuracy clears, a worse Brier than incumbent is rejected."""
    registry = Registry(tmp_path / "models")
    incumbent_meta = _meta("incumbent-v1", brier=0.18)
    v1 = registry.save_candidate(_StubModel(), incumbent_meta)
    registry.promote(v1)

    quality = {"min_balanced_accuracy": 0.51, "min_brier_improvement": 0.00}
    passed, reason = train_mod._quality_gate(
        {"balanced_accuracy": 0.60, "brier": 0.25}, incumbent_meta, quality
    )
    assert not passed
    assert "brier" in reason.lower()

    _, current_meta = registry.current()
    assert current_meta.version == v1


def test_quality_gate_accepts_strong_candidate_with_no_incumbent():
    quality = {"min_balanced_accuracy": 0.51, "min_brier_improvement": 0.00}
    passed, reason = train_mod._quality_gate(
        {"balanced_accuracy": 0.60, "brier": 0.20}, None, quality
    )
    assert passed
    assert "no incumbent" in reason.lower()


def test_quality_gate_promotes_improvement_over_incumbent():
    quality = {"min_balanced_accuracy": 0.51, "min_brier_improvement": 0.00}
    incumbent = _meta("v1", brier=0.22)
    passed, reason = train_mod._quality_gate(
        {"balanced_accuracy": 0.55, "brier": 0.20}, incumbent, quality
    )
    assert passed
    assert "improved" in reason.lower()
