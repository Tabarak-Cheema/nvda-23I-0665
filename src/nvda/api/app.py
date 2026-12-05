"""FastAPI application: student-hosted endpoints + agent lifecycle."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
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



_LANDING_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>NVDA Direction Prediction Service</title>
  <style>
    body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif;
            max-width: 780px; margin: 3rem auto; padding: 0 1rem; color: #1a1a1a; }}
    h1 {{ margin-bottom: 0.25rem; }}
    .sub {{ color: #555; margin-bottom: 1.5rem; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
    th, td {{ text-align: left; padding: 0.55rem 0.75rem;
              border-bottom: 1px solid #e2e2e2; }}
    th {{ background: #fafafa; font-weight: 600; }}
    code {{ font-family: Menlo, Consolas, monospace; background: #f4f4f4;
            padding: 0.1rem 0.35rem; border-radius: 3px; font-size: 0.92em; }}
    a {{ color: #0969da; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .pill {{ display: inline-block; padding: 0.1rem 0.5rem; border-radius: 10px;
             font-size: 0.75rem; font-weight: 600; margin-left: 0.5rem; }}
    .get {{ background: #dafbe1; color: #116329; }}
    .post {{ background: #fff8c5; color: #7d4e00; }}
    footer {{ margin-top: 2rem; color: #888; font-size: 0.85rem; }}
  </style>
</head>
<body>
  <h1>NVDA Direction Prediction Service</h1>
  <p class="sub">Roll number <code>{roll_no}</code> &middot; mode <code>{mode}</code>
     &middot; <a href="https://github.com/Tabarak-Cheema/nvda-23I-0665">source</a></p>

  <p>Subscription-style research API that estimates, at the close of each NVDA
  trading session, the probability that the next session closes higher. The
  service self-trains on first boot, promotes models through a quality gate,
  detects drift, and (in replay mode) submits predictions to a central API.</p>

  <table>
    <tr><th>Endpoint</th><th>Purpose</th></tr>
    <tr><td><a href="/health">/health</a> <span class="pill get">GET</span></td>
        <td>Liveness. Returns <code>status</code> + <code>roll_no</code>.</td></tr>
    <tr><td><a href="/ready">/ready</a> <span class="pill get">GET</span></td>
        <td>Readiness. 503 until a model is promoted; then
            <code>{{ready, model_version}}</code>.</td></tr>
    <tr><td><a href="/prediction/latest">/prediction/latest</a>
            <span class="pill get">GET</span></td>
        <td>Last submitted prediction envelope (404 before the first event).</td></tr>
    <tr><td><a href="/agent/status">/agent/status</a>
            <span class="pill get">GET</span></td>
        <td>Agent state, last event, drift flag, last receipt id.</td></tr>
    <tr><td><a href="/metrics">/metrics</a>
            <span class="pill get">GET</span></td>
        <td>Prometheus exposition. Includes <code>nvda_predictions_total</code>,
            <code>nvda_drift_detected</code>, <code>nvda_data_quality_rate</code>,
            <code>nvda_model_retrains_total</code> and more.</td></tr>
    <tr><td><code>/admin/alert-test</code>
            <span class="pill post">POST</span></td>
        <td>Fire a test alert to the configured Slack webhook. Verifies the
            alerting path from any deployment.</td></tr>
  </table>

  <footer>
    FastAPI + GradientBoosting (scikit-learn) + MLflow + Prometheus + Alertmanager.
    See README on GitHub for the full architecture.
  </footer>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    settings = get_settings()
    return _LANDING_HTML.format(roll_no=settings.roll_no, mode=settings.data_mode)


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
