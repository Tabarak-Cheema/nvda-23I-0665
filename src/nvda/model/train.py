"""
Training pipeline:
  1. Load canonical NVDA CSV.
  2. Validate; drop unsafe rows.
  3. Build features (past-only).
  4. Chronological holdout split.
  5. Fit GradientBoostingClassifier.
  6. Evaluate (balanced accuracy, Brier, raw accuracy).
  7. MLflow run with params/metrics/artifacts.
  8. Quality gate vs incumbent.
  9. Save candidate + promote if gate passes.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, brier_score_loss

from nvda.config import get_settings
from nvda.data.features import FEATURE_COLUMNS, build_features, xy_training_matrix
from nvda.data.ingest import load_canonical
from nvda.data.validate import safe_rows, summarize, validate_bars
from nvda.model.registry import ModelMetadata, Registry
from nvda.utils.hashing import sha256_file

log = logging.getLogger(__name__)


def _load_params(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text()) if path.exists() else {}




def _mlflow_log_run(tracking_uri: str, experiment: str, *, model, gb_params: dict,
                    metrics: dict, trained_through: str, dataset_path, holdout_size: int,
                    attempts: int = 8, delay_s: float = 1.0) -> str:
    """Log a training run to MLflow. Returns run_id, or "" if tracking is down."""
    import time
    try:
        mlflow.set_tracking_uri(tracking_uri)
        for _ in range(attempts):
            try:
                mlflow.set_experiment(experiment)
                break
            except Exception:  # noqa: BLE001
                time.sleep(delay_s)
        else:
            log.warning("MLflow unreachable at %s; skipping tracking", tracking_uri)
            return ""
        with mlflow.start_run() as run:
            mlflow.log_params({**gb_params, "holdout_size": holdout_size,
                                "n_features": len(FEATURE_COLUMNS)})
            mlflow.log_metrics(metrics)
            mlflow.log_param("trained_through", trained_through)
            mlflow.log_param("dataset_path", str(dataset_path))
            mlflow.sklearn.log_model(model, artifact_path="model",
                                     serialization_format="cloudpickle")
            return run.info.run_id
    except Exception as e:  # noqa: BLE001 - tracking is best-effort
        log.warning("MLflow logging failed (%s); proceeding without tracking", e)
        return ""

def train(dataset_path: Path, params_path: Path = Path("params.yaml")) -> dict:
    settings = get_settings()
    params = _load_params(params_path)
    gb_params = params.get("model", {}).get("gradient_boosting", {
        "n_estimators": 200, "max_depth": 3, "learning_rate": 0.05,
        "subsample": 0.8, "random_state": 42,
    })
    holdout_size = int(params.get("split", {}).get("holdout_size", 150))
    quality = params.get("quality_gate", {"min_balanced_accuracy": 0.50, "min_brier_improvement": 0.0})

    log.info("Loading dataset: %s", dataset_path)
    df = load_canonical(Path(dataset_path))
    issues = validate_bars(df)
    log.info("Validation summary: %s", summarize(issues))
    df = safe_rows(df, issues)

    featured = build_features(df)
    X, y, dates = xy_training_matrix(featured)
    if len(X) <= holdout_size + 50:
        raise ValueError(f"Dataset too small: {len(X)} usable rows, holdout_size={holdout_size}")

    X_tr, X_te = X.iloc[:-holdout_size], X.iloc[-holdout_size:]
    y_tr, y_te = y.iloc[:-holdout_size], y.iloc[-holdout_size:]
    dates_tr = dates.iloc[:-holdout_size]
    trained_through = str(dates_tr.iloc[-1])

    model = GradientBoostingClassifier(**gb_params).fit(X_tr, y_tr)

    y_prob = model.predict_proba(X_te)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(y_te, y_pred)),
        "brier": float(brier_score_loss(y_te, y_prob)),
        "accuracy": float((y_pred == y_te).mean()),
        "n_train": int(len(X_tr)),
        "n_holdout": int(len(X_te)),
        "positive_rate_train": float(y_tr.mean()),
    }
    log.info("Metrics: %s", metrics)

    # MLflow run (optional — tracking failure must not block promotion)
    run_id = _mlflow_log_run(
        settings.mlflow_tracking_uri, settings.mlflow_experiment,
        model=model, gb_params=gb_params, metrics=metrics,
        trained_through=trained_through, dataset_path=dataset_path,
        holdout_size=holdout_size,
    )

    # Quality gate vs incumbent
    registry = Registry(settings.models_path)
    _incumbent_model, incumbent_meta = registry.current()
    gate_passed, gate_reason = _quality_gate(metrics, incumbent_meta, quality)

    # Persist candidate regardless; promote only on pass
    version = Registry.new_version()
    meta = ModelMetadata(
        version=version,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        trained_through=trained_through,
        data_sha256=sha256_file(Path(dataset_path)),
        model_sha256="",  # filled by Registry.save_candidate
        metrics=metrics,
        feature_columns=FEATURE_COLUMNS,
        params={"gradient_boosting": gb_params, "holdout_size": holdout_size,
                "mlflow_run_id": run_id},
    )
    registry.save_candidate(model, meta)

    outcome = "rejected"
    if gate_passed:
        registry.promote(version)
        outcome = "promoted"
    log.info("Quality gate: %s (%s). Version %s", outcome.upper(), gate_reason, version)

    # Evidence manifest
    _write_manifest(settings.evidence_path / "model_manifest.json",
                    version=version, metrics=metrics, meta=meta,
                    run_id=run_id, outcome=outcome, reason=gate_reason)

    return {"version": version, "metrics": metrics, "outcome": outcome,
            "reason": gate_reason, "mlflow_run_id": run_id}


def _quality_gate(metrics: dict, incumbent_meta, quality: dict) -> tuple[bool, str]:
    bacc = metrics["balanced_accuracy"]
    brier = metrics["brier"]
    min_bacc = quality.get("min_balanced_accuracy", 0.50)
    if bacc < min_bacc:
        return False, f"balanced_accuracy {bacc:.4f} < {min_bacc}"
    if incumbent_meta is None:
        return True, "no incumbent; candidate accepted"
    inc_brier = incumbent_meta.metrics.get("brier", float("inf"))
    improvement = inc_brier - brier
    if improvement < float(quality.get("min_brier_improvement", 0.0)):
        return False, f"brier {brier:.4f} vs incumbent {inc_brier:.4f} (improvement {improvement:.4f})"
    return True, f"bacc={bacc:.4f}; brier improved by {improvement:.4f}"


def _write_manifest(path: Path, *, version: str, metrics: dict, meta: ModelMetadata,
                    run_id: str, outcome: str, reason: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_version": version,
        "model_sha256": meta.model_sha256,
        "data_sha256": meta.data_sha256,
        "trained_through": meta.trained_through,
        "mlflow_run_id": run_id,
        "metrics": metrics,
        "quality_gate": {"outcome": outcome, "reason": reason},
        "feature_columns": meta.feature_columns,
        "created_utc": meta.created_utc,
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to NVDA canonical CSV")
    ap.add_argument("--params", default="params.yaml")
    args = ap.parse_args()
    result = train(Path(args.dataset), Path(args.params))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
