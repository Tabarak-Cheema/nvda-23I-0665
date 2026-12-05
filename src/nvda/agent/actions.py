"""Enumerations and shared record builders for agent evidence/predictions."""
from __future__ import annotations

from typing import Any, Literal

ACTION = Literal[
    "FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN",
    "QUALITY_CHECK", "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR",
]

REASON_CODE = Literal[
    "OK", "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE",
]


def build_prediction_envelope(
    *, roll_no: str, session_id: str, event_id: str, as_of: str, target_date: str,
    probability_up: float | None, direction: str | None,
    model_version: str | None, model_sha256: str | None,
    trained_through: str | None, data_sha256: str | None,
    drift_detected: bool, status: Literal["PREDICTED", "ABSTAINED"] = "PREDICTED",
    reason_code: str = "OK", symbol: str = "NVDA", schema_version: str = "1.0",
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "roll_no": roll_no,
        "session_id": session_id,
        "event_id": event_id,
        "symbol": symbol,
        "as_of": as_of,
        "target_date": target_date,
        "status": status,
        "direction": direction,
        "probability_up": probability_up,
        "model_version": model_version,
        "model_sha256": model_sha256,
        "trained_through": trained_through,
        "data_sha256": data_sha256,
        "drift_detected": bool(drift_detected),
        "reason_code": reason_code,
    }


def build_agent_event(
    *, roll_no: str, session_id: str, event_id: str | None, evidence_id: str,
    timestamp_utc: str, action: ACTION, outcome: str,
    model_version: str | None, details: dict[str, Any],
    schema_version: str = "1.0",
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "roll_no": roll_no,
        "session_id": session_id,
        "event_id": event_id,
        "evidence_id": evidence_id,
        "timestamp_utc": timestamp_utc,
        "action": action,
        "outcome": outcome,
        "model_version": model_version,
        "details": details,
    }
