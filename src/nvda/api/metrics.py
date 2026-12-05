"""Prometheus metric definitions used across the service."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

predictions_total = Counter(
    "nvda_predictions_total",
    "Total prediction outcomes submitted or attempted.",
    ["status"],  # PREDICTED | ABSTAINED
)

data_validation_failures = Counter(
    "nvda_data_validation_failures_total",
    "Count of per-row validation failures observed on inbound snapshots.",
)

data_quality_rate = Gauge(
    "nvda_data_quality_rate",
    "Fraction of rows in the most recent snapshot that passed validation (0..1).",
)

drift_detected = Gauge(
    "nvda_drift_detected",
    "1 if the most recent drift check flagged drift, else 0.",
)

drift_statistic = Gauge(
    "nvda_drift_statistic",
    "PSI value from the most recent drift check (NaN if not enough data).",
)

model_retrains = Counter(
    "nvda_model_retrains_total",
    "Retraining outcomes.",
    ["outcome"],  # promoted | rejected | failed
)

prediction_latency = Histogram(
    "nvda_prediction_latency_seconds",
    "Event processing duration excluding polling.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)

submission_failures = Counter(
    "nvda_submission_failures_total",
    "Failures when submitting predictions or evidence to the central API.",
)

bootstrap_training_state = Gauge(
    "nvda_bootstrap_training_state",
    "1 if a bootstrap training run is in progress, else 0.",
)
