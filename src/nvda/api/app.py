"""FastAPI application: student-hosted endpoints + agent lifecycle."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda.agent.loop import ReplayAgent
from nvda.alerting.slack import post_message as slack_post
from nvda.api import metrics as m
from nvda.config import get_settings
from nvda.model.bootstrap import launch_bootstrap
from nvda.model.predict import current_metadata
from nvda.utils.logging import setup_logging

log = logging.getLogger("nvda.api")

_agent: ReplayAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    setup_logging("INFO")
    settings = get_settings()
    log.info("Starting NVDA service, mode=%s roll_no=%s", settings.data_mode, settings.roll_no)

    # First-boot training: kick off in background if no promoted model.
    launch_bootstrap(settings)

    if settings.is_replay:
        if not (settings.market_api_url and settings.market_api_token and settings.session_id):
            raise RuntimeError(
                "DATA_MODE=replay requires MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID"
            )
        _agent = ReplayAgent(settings)
        _agent.start()
    yield
    if _agent is not None:
        _agent.stop()


app = FastAPI(title="NVDA Market Intelligence", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": get_settings().roll_no}


@app.get("/ready")
def ready():
    meta = current_metadata()
    if meta is None:
        raise HTTPException(status_code=503, detail={"ready": False, "model_version": None})
    return {"ready": True, "model_version": meta.version}


@app.get("/prediction/latest")
def latest_prediction():
    if _agent is not None:
        snap = _agent.state.snapshot()
        if snap.last_prediction is None:
            raise HTTPException(status_code=404, detail="No prediction yet")
        return snap.last_prediction
    raise HTTPException(status_code=404, detail="No prediction yet (offline mode)")


@app.post("/admin/alert-test")
def admin_alert_test():
    """Fire a test alert to the configured Slack webhook.

    Lets evaluators verify Slack delivery against any deployment
    (Render-hosted or local) regardless of whether Alertmanager is wired
    up at that site. The local Compose stack still uses the real
    Prometheus -> Alertmanager -> Slack path; this is additive.
    """
    settings = get_settings()
    text = (f"[CRITICAL] NvdaDriftDetected - test alert from "
            f"roll_no={settings.roll_no}; data_mode={settings.data_mode}. "
            f"Confirms the Slack delivery path is live.")
    status, body = slack_post(settings.slack_webhook_url, text)
    if status == 0:
        raise HTTPException(status_code=400, detail="SLACK_WEBHOOK_URL not set")
    if status < 200 or status >= 300:
        raise HTTPException(status_code=502,
                            detail={"slack_status": status, "slack_body": body})
    return {"sent": True, "slack_status": status}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/agent/status")
def agent_status():
    settings = get_settings()
    if _agent is None:
        meta = current_metadata()
        return {
            "roll_no": settings.roll_no,
            "last_event_id": None,
            "state": "OFFLINE",
            "last_action": None,
            "model_version": meta.version if meta else None,
            "drift_detected": False,
            "last_receipt_id": None,
        }
    s = _agent.state.snapshot()
    return {
        "roll_no": s.roll_no or settings.roll_no,
        "last_event_id": s.last_event_id,
        "state": s.state,
        "last_action": s.last_action,
        "model_version": s.model_version,
        "drift_detected": s.drift_detected,
        "last_receipt_id": s.last_receipt_id,
    }


# Reference the module to ensure metric objects are registered before first scrape.
_ = (m.predictions_total, m.data_validation_failures, m.data_quality_rate,
     m.drift_detected, m.drift_statistic, m.model_retrains, m.prediction_latency,
     m.submission_failures, m.bootstrap_training_state)


def main() -> None:
    uvicorn.run("nvda.api.app:app", host="0.0.0.0", port=8000, log_level="info")


if __name__ == "__main__":
    main()
