"""
System-level contract tests: data-quality vs drift.

The agent MUST abstain with reason_code='INVALID_DATA' when quality_rate
falls below settings.min_data_quality_rate, WITHOUT ever setting
drift_detected=1. Drift and data-quality are distinct signals.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nvda.agent.loop import ReplayAgent
from nvda.api import metrics as m
from nvda.config import Settings
from nvda.drift.detector import DriftResult
from nvda.model.predict import PredictionResult

# ---------- helpers ----------

def _synthetic_clean(n: int, seed: int = 0) -> list[dict]:
    """Return a list of clean bar dicts (JSON-shaped, like the API returns)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n).strftime("%Y-%m-%d")
    base = 100.0 + rng.normal(0, 1, size=n).cumsum() * 0.5
    low = base - 1.0
    high = base + 1.0
    open_ = np.clip(base + rng.normal(0, 0.1, size=n), low, high)
    close = np.clip(base + rng.normal(0, 0.1, size=n), low, high)
    vol = rng.integers(1_000_000, 10_000_000, size=n)
    bars = []
    for i in range(n):
        bars.append({
            "date": str(dates[i]),
            "open": float(open_[i]),
            "high": float(high[i]),
            "low": float(low[i]),
            "close": float(close[i]),
            "volume": int(vol[i]),
        })
    return bars


def _session(session_id="S1", event_id="E1",
             as_of="2024-06-03", next_session="2024-06-04") -> dict:
    return {
        "phase": "OPEN",
        "session_id": session_id,
        "event_id": event_id,
        "as_of": as_of,
        "next_session": next_session,
        "poll_seconds": 5,
    }


def _bars_resp(bars: list[dict], session: dict) -> dict:
    return {
        "session_id": session["session_id"],
        "event_id": session["event_id"],
        "as_of": session["as_of"],
        "bars": bars,
    }


def _drift_gauge_value() -> float:
    return m.drift_detected.collect()[0].samples[0].value


# ---------- fixtures ----------

@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    ev = tmp_path / "evidence"
    md = tmp_path / "models"
    ev.mkdir(parents=True, exist_ok=True)
    md.mkdir(parents=True, exist_ok=True)
    return Settings(
        ROLL_NO="23I-TEST",
        EVIDENCE_PATH=str(ev),
        MODELS_PATH=str(md),
        MARKET_API_URL="",
        MARKET_API_TOKEN="",
        DATASET_PATH=str(tmp_path / "does-not-exist.csv"),
        DRIFT_MIN_SAMPLES=60,
        MIN_DATA_QUALITY_RATE=0.80,
    )


@pytest.fixture
def agent(settings, monkeypatch):
    a = ReplayAgent(settings=settings)
    # Stub out all network: _submit calls these.
    monkeypatch.setattr(a.client, "post_prediction",
                        lambda env: (200, {"receipt_id": "rx"}))
    monkeypatch.setattr(a.client, "post_agent_event",
                        lambda env: (200, {"receipt_id": "rx"}))
    # Reset the drift gauge so cross-test leakage can't mask bugs.
    m.drift_detected.set(0)
    return a


# ---------- tests ----------

def test_abstain_on_low_quality_data_without_flagging_drift(agent, monkeypatch):
    """~60% of rows invalid -> ABSTAIN with INVALID_DATA, drift NOT flagged."""
    sess = _session()
    bars = _synthetic_clean(300, seed=1)
    # Make ~60% of rows have negative volume (definite row-level failures).
    rng = np.random.default_rng(0)
    bad_idx = rng.choice(300, size=180, replace=False)
    for i in bad_idx:
        bars[i]["volume"] = -1

    monkeypatch.setattr(agent.client, "get_bars", lambda limit=750: _bars_resp(bars, sess))

    agent._handle_open(sess)

    pred = agent.state.snapshot().last_prediction
    assert pred is not None, "agent did not record a prediction envelope"
    assert pred["status"] == "ABSTAINED"
    assert pred["reason_code"] == "INVALID_DATA"
    assert pred["drift_detected"] is False
    # Critically: the drift gauge was NEVER set to 1 in this run.
    assert _drift_gauge_value() == 0
    assert agent.state.snapshot().drift_detected is False


def test_abstain_on_insufficient_safe_rows(agent, monkeypatch):
    """Clean but too few rows -> ABSTAIN with INSUFFICIENT_DATA."""
    sess = _session(session_id="S2", event_id="E2")
    bars = _synthetic_clean(20, seed=2)  # below drift_min_samples=60

    monkeypatch.setattr(agent.client, "get_bars", lambda limit=750: _bars_resp(bars, sess))

    agent._handle_open(sess)

    pred = agent.state.snapshot().last_prediction
    assert pred is not None
    assert pred["status"] == "ABSTAINED"
    assert pred["reason_code"] == "INSUFFICIENT_DATA"
    assert pred["drift_detected"] is False
    assert _drift_gauge_value() == 0


def test_clean_data_path_predicts(agent, monkeypatch):
    """Clean, sufficient data + a (mocked) promoted model -> PREDICTED."""
    sess = _session(session_id="S3", event_id="E3")
    bars = _synthetic_clean(300, seed=3)

    monkeypatch.setattr(agent.client, "get_bars", lambda limit=750: _bars_resp(bars, sess))

    fake_pred = PredictionResult(
        probability_up=0.73, direction="UP",
        model_version="nvda-test-v1",
        model_sha256="deadbeef" * 8,
        trained_through="2024-05-31",
    )
    monkeypatch.setattr("nvda.agent.loop.predict_latest", lambda featured: fake_pred)

    agent._handle_open(sess)

    pred = agent.state.snapshot().last_prediction
    assert pred is not None, "no prediction envelope recorded"
    assert pred["status"] == "PREDICTED"
    assert pred["reason_code"] == "OK"
    assert pred["model_version"] == "nvda-test-v1"
    assert pred["probability_up"] == pytest.approx(0.73)


def test_drift_metric_is_recorded_when_clean_and_shifted(agent, monkeypatch):
    """Clean data + drift detected -> gauge set to 1, still PREDICTS (drift != abstain)."""
    sess = _session(session_id="S4", event_id="E4")
    bars = _synthetic_clean(300, seed=4)

    monkeypatch.setattr(agent.client, "get_bars", lambda limit=750: _bars_resp(bars, sess))

    # Force drift detection without relying on a reference dataset.
    monkeypatch.setattr(
        agent, "_drift_check",
        lambda safe_df: DriftResult(
            detected=True, statistic=0.4, threshold=0.2,
            n_reference=240, n_recent=len(safe_df),
        ),
    )
    fake_pred = PredictionResult(
        probability_up=0.42, direction="DOWN",
        model_version="nvda-test-v2",
        model_sha256="cafef00d" * 8,
        trained_through="2024-05-31",
    )
    monkeypatch.setattr("nvda.agent.loop.predict_latest", lambda featured: fake_pred)

    agent._handle_open(sess)

    pred = agent.state.snapshot().last_prediction
    assert pred is not None
    assert pred["status"] == "PREDICTED", (
        f"drift alone must not force abstain; got {pred.get('reason_code')}"
    )
    assert pred["drift_detected"] is True
    # Prometheus gauge reflects the drift signal.
    assert _drift_gauge_value() == 1
    assert agent.state.snapshot().drift_detected is True
