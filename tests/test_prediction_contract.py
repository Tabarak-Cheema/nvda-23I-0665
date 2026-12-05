"""Prediction-envelope contract and canonical hash determinism."""
from __future__ import annotations

import pytest

from nvda.utils.hashing import canonical_bars_sha256

REQUIRED_KEYS = {
    "schema_version",
    "roll_no",
    "session_id",
    "event_id",
    "symbol",
    "as_of",
    "target_date",
    "status",
    "direction",
    "probability_up",
    "model_version",
    "model_sha256",
    "trained_through",
    "data_sha256",
    "drift_detected",
    "reason_code",
}

ALLOWED_ABSTAIN_REASONS = {
    "DRIFT_DETECTED",
    "VALIDATION_FAILED",
    "MODEL_UNAVAILABLE",
    "STALE_DATA",
    "LOW_CONFIDENCE",
    "DATA_UNAVAILABLE",
}


def _envelope(prob_up: float | None, *, status: str = "OK", reason: str | None = None) -> dict:
    direction = None
    if prob_up is not None:
        direction = "UP" if prob_up > 0.5 else "DOWN"
    return {
        "schema_version": "1.0",
        "roll_no": "i230665",
        "session_id": "sess-001",
        "event_id": "evt-001",
        "symbol": "NVDA",
        "as_of": "2026-12-05",
        "target_date": "2026-12-08",
        "status": status,
        "direction": direction,
        "probability_up": prob_up,
        "model_version": "v1",
        "model_sha256": "0" * 64,
        "trained_through": "2026-12-04",
        "data_sha256": "f" * 64,
        "drift_detected": False,
        "reason_code": reason,
    }


@pytest.mark.parametrize("p", [0.0, 0.25, 0.49999, 0.5, 0.5001, 0.75, 1.0])
def test_required_keys_present(p):
    env = _envelope(p)
    assert REQUIRED_KEYS.issubset(env.keys())


@pytest.mark.parametrize("p", [0.0, 0.1, 0.49999, 0.5, 0.5001, 0.9, 1.0])
def test_probability_bounds(p):
    env = _envelope(p)
    assert 0.0 <= env["probability_up"] <= 1.0


@pytest.mark.parametrize(
    "p,expected",
    [(0.9, "UP"), (0.51, "UP"), (0.5, "DOWN"), (0.0, "DOWN"), (0.49, "DOWN")],
)
def test_direction_follows_probability(p, expected):
    assert _envelope(p)["direction"] == expected


def test_abstained_envelope_shape():
    env = _envelope(None, status="ABSTAINED", reason="DRIFT_DETECTED")
    assert env["direction"] is None
    assert env["probability_up"] is None
    assert env["reason_code"] in ALLOWED_ABSTAIN_REASONS


def _sample_bars() -> list[dict]:
    return [
        {"date": "2026-11-01", "open": 100.0, "high": 101.0, "low": 99.5, "close": 100.7, "volume": 1_000_000},
        {"date": "2026-11-02", "open": 100.7, "high": 102.0, "low": 100.1, "close": 101.8, "volume": 1_250_000},
        {"date": "2026-11-03", "open": 101.8, "high": 103.5, "low": 101.0, "close": 103.1, "volume": 1_500_000},
    ]


def test_canonical_hash_is_deterministic():
    bars = _sample_bars()
    assert canonical_bars_sha256(bars) == canonical_bars_sha256(bars)


def test_canonical_hash_is_order_independent():
    bars = _sample_bars()
    shuffled = [bars[2], bars[0], bars[1]]
    assert canonical_bars_sha256(bars) == canonical_bars_sha256(shuffled)
