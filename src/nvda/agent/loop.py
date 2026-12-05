"""
Deterministic agent loop. Polls the instructor API, dispatches actions, persists
every step as JSONL evidence, and submits predictions idempotently.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any

import pandas as pd

from nvda.agent.actions import build_agent_event, build_prediction_envelope
from nvda.agent.state import StateStore
from nvda.client.market_api import MarketAPIClient, MarketAPIError
from nvda.config import Settings, get_settings
from nvda.data.features import build_features
from nvda.data.ingest import load_canonical
from nvda.data.validate import safe_rows, summarize, validate_bars
from nvda.drift.detector import detect as detect_drift
from nvda.model.predict import predict_latest
from nvda.utils.hashing import canonical_bars_sha256
from nvda.utils.logging import JsonlWriter, utc_now_iso

log = logging.getLogger(__name__)


class ReplayAgent:
    """Polls instructor API; on OPEN events, generates one decision and submits."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = MarketAPIClient()
        self.state = StateStore(self.settings.evidence_path / "state.json", self.settings.roll_no)
        self.predictions_log = JsonlWriter(self.settings.evidence_path / "predictions.jsonl")
        self.events_log = JsonlWriter(self.settings.evidence_path / "agent_events.jsonl")
        self.receipts_log = JsonlWriter(self.settings.evidence_path / "agent_receipts.jsonl")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- lifecycle ----

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nvda-agent", daemon=True)
        self._thread.start()
        log.info("Replay agent started")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.client.close()
        log.info("Replay agent stopped")

    # ---- main loop ----

    def _run(self) -> None:
        from nvda.api import metrics as m
        poll = max(1, self.settings.poll_seconds)
        while not self._stop.is_set():
            try:
                session = self.client.get_session()
                phase = session.get("phase", "WAITING")
                poll = int(session.get("poll_seconds") or self.settings.poll_seconds)

                self.state.update(state=phase, last_session_id=session.get("session_id"))

                if phase == "OPEN":
                    self._handle_open(session)
                elif phase == "FINISHED":
                    self._handle_finished(session)
                # WAITING, CLOSED: just keep polling
            except MarketAPIError as e:
                m.submission_failures.inc() if e.status and e.status >= 500 else None
                log.warning("API error: %s", e)
            except Exception as e:
                log.exception("Agent loop error: %s", e)

            self._stop.wait(poll)

    # ---- event handlers ----

    def _handle_open(self, session: dict[str, Any]) -> None:
        from nvda.api import metrics as m
        event_id = session.get("event_id")
        as_of = session.get("as_of")
        target_date = session.get("next_session")
        session_id = session.get("session_id", "")

        if not event_id or self.state.already_processed(event_id):
            return

        t0 = time.perf_counter()
        bars_resp = self._fetch_and_verify(session)
        if bars_resp is None:
            return
        bars = bars_resp.get("bars", [])
        data_sha = canonical_bars_sha256(bars)

        # Validate first; keep data quality and drift as DISTINCT signals.
        df = pd.DataFrame(bars)
        issues = validate_bars(df)
        row_issue_idxs = {i.index for i in issues if i.index >= 0}
        n_total = max(len(df), 1)
        quality_rate = 1.0 - (len(row_issue_idxs) / n_total)
        m.data_quality_rate.set(quality_rate)
        if issues:
            m.data_validation_failures.inc(len(issues))
            self._emit_event(session_id, event_id, "VALIDATE", "ISSUES_FOUND",
                             {"summary": summarize(issues), "quality_rate": quality_rate})

        # Data-quality gate: too dirty -> ABSTAIN as data problem (NOT drift).
        if quality_rate < self.settings.min_data_quality_rate:
            self._abstain(session, data_sha, "INVALID_DATA",
                          f"quality {quality_rate:.2f} < min {self.settings.min_data_quality_rate}")
            return

        safe_df = safe_rows(df, issues)
        if len(safe_df) < self.settings.drift_min_samples:
            self._abstain(session, data_sha, "INSUFFICIENT_DATA",
                          f"only {len(safe_df)} safe rows available")
            return

        # Drift check runs ONLY on clean data. A clean-but-shifted distribution
        # is drift; malformed rows alone are a data-quality issue above.
        drift = self._drift_check(safe_df)
        m.drift_detected.set(1 if drift.detected else 0)
        m.drift_statistic.set(drift.statistic)
        self._emit_event(session_id, event_id, "DRIFT_CHECK",
                         "DETECTED" if drift.detected else "CLEAN",
                         {"statistic": drift.statistic, "threshold": drift.threshold,
                          "n_reference": drift.n_reference, "n_recent": drift.n_recent,
                          "quality_rate": quality_rate})
        self.state.update(drift_detected=drift.detected)

        # Predict
        featured = build_features(safe_df)
        try:
            pred = predict_latest(featured)
        except Exception as e:
            log.exception("Prediction error")
            self._abstain(session, data_sha, "MODEL_UNAVAILABLE", str(e))
            return

        if pred is None:
            self._abstain(session, data_sha, "MODEL_UNAVAILABLE", "no promoted model")
            return

        envelope = build_prediction_envelope(
            roll_no=self.settings.roll_no, session_id=session_id, event_id=event_id,
            as_of=as_of, target_date=target_date,
            probability_up=pred.probability_up, direction=pred.direction,
            model_version=pred.model_version, model_sha256=pred.model_sha256,
            trained_through=pred.trained_through, data_sha256=data_sha,
            drift_detected=drift.detected, status="PREDICTED", reason_code="OK",
        )
        self._emit_event(session_id, event_id, "PREDICT", "OK",
                         {"probability_up": pred.probability_up, "direction": pred.direction,
                          "model_version": pred.model_version})
        receipt_id = self._submit(envelope)
        self._emit_event(session_id, event_id, "SUBMIT",
                         "ACCEPTED" if receipt_id else "FAILED",
                         {"receipt_id": receipt_id})
        self.state.update(last_event_id=event_id, last_prediction=envelope,
                          model_version=pred.model_version, last_action="PREDICT")
        self.state.mark_processed(event_id)

        m.prediction_latency.observe(time.perf_counter() - t0)
        m.predictions_total.labels(status="PREDICTED").inc()

        # Automatic retraining on genuine drift (clean data + PSI above threshold).
        if drift.detected:
            self._maybe_trigger_retrain(session_id, event_id, drift)

    def _handle_finished(self, session: dict[str, Any]) -> None:
        # Flush. No new predictions. State already reflects phase.
        self.state.update(state="FINISHED", last_action="FINISHED")

    # ---- actions ----

    def _fetch_and_verify(self, session: dict[str, Any]) -> dict | None:
        session_id = session.get("session_id")
        event_id = session.get("event_id")
        as_of = session.get("as_of")
        try:
            resp = self.client.get_bars(limit=self.settings.bars_limit)
            self._emit_event(session_id, event_id, "FETCH", "OK",
                             {"n_bars": len(resp.get("bars", []))})
        except MarketAPIError as e:
            self._emit_event(session_id, event_id, "FETCH", "ERROR",
                             {"status": e.status, "message": str(e)})
            return None

        if resp.get("session_id") != session_id or resp.get("event_id") != event_id \
                or resp.get("as_of") != as_of:
            self._emit_event(session_id, event_id, "FETCH", "EVENT_MISMATCH", {"resp": {
                "session_id": resp.get("session_id"), "event_id": resp.get("event_id"),
                "as_of": resp.get("as_of"),
            }})
            return None
        return resp

    def _drift_check(self, recent_df: pd.DataFrame):
        ref_path = self.settings.dataset_path
        try:
            ref_df = load_canonical(ref_path)
        except FileNotFoundError:
            # reference missing -> conservative: no drift flagged
            from nvda.drift.detector import DriftResult
            return DriftResult(False, 0.0, self.settings.drift_psi_threshold, 0, len(recent_df))
        return detect_drift(
            ref_df.tail(self.settings.drift_min_samples * 4),
            recent_df,
            threshold=self.settings.drift_psi_threshold,
            min_samples=self.settings.drift_min_samples,
        )

    def _submit(self, envelope: dict[str, Any]) -> str | None:
        from nvda.api import metrics as m
        # Persist envelope *before* sending, per contract.
        self.predictions_log.append({
            "timestamp_utc": utc_now_iso(),
            "roll_no": envelope["roll_no"],
            "session_id": envelope["session_id"],
            "event_id": envelope["event_id"],
            "attempt_no": 1,
            "payload": envelope,
            "http_status": None,
            "receipt": None,
            "error": None,
        })
        try:
            status, body = self.client.post_prediction(envelope)
            # 200 (idempotent replay) and 201 (new) BOTH carry a valid receipt.
            # 409 means a conflicting duplicate or stale event - do NOT retry the
            # same envelope, but do NOT count as a transport failure either.
            if status in (200, 201):
                receipt = body
                self.state.update(last_receipt_id=receipt.get("receipt_id"))
            else:
                receipt = None
                if status != 409:
                    m.submission_failures.inc()
            receipt_id = receipt.get("receipt_id") if receipt else None
            self.predictions_log.append({
                "timestamp_utc": utc_now_iso(),
                "roll_no": envelope["roll_no"],
                "session_id": envelope["session_id"],
                "event_id": envelope["event_id"],
                "attempt_no": 2,
                "payload": envelope,
                "http_status": status,
                "receipt": receipt,
                "error": None if receipt else body.get("message"),
            })
            return receipt_id
        except MarketAPIError as e:
            m.submission_failures.inc()
            self.predictions_log.append({
                "timestamp_utc": utc_now_iso(),
                "roll_no": envelope["roll_no"],
                "session_id": envelope["session_id"],
                "event_id": envelope["event_id"],
                "attempt_no": 2,
                "payload": envelope,
                "http_status": e.status,
                "receipt": None,
                "error": str(e),
            })
            return None


    # ----- automatic retraining on drift -----

    def _maybe_trigger_retrain(self, session_id: str, event_id: str,
                                drift) -> None:
        """Launch a one-shot background retrain if one isn't already running.

        Enforces the rubric's "every new actionable drift alert must automatically
        initiate retraining" without blocking the next event.
        """
        import threading
        if getattr(self, "_retrain_lock", None) is None:
            self._retrain_lock = threading.Lock()
        if getattr(self, "_retrain_in_flight", False):
            self._emit_event(session_id, event_id, "RETRAIN_REQUESTED", "SKIPPED",
                             {"reason": "retrain already in progress"})
            return
        self._emit_event(session_id, event_id, "RETRAIN_REQUESTED", "QUEUED",
                         {"trigger": "drift", "statistic": drift.statistic,
                          "threshold": drift.threshold})
        t = threading.Thread(
            target=self._run_retrain, name="nvda-retrain", daemon=True,
            args=(session_id, event_id),
        )
        with self._retrain_lock:
            self._retrain_in_flight = True
        t.start()

    def _run_retrain(self, session_id: str, event_id: str) -> None:
        from nvda.api import metrics as m
        from nvda.model.train import train
        try:
            self._emit_event(session_id, event_id, "TRAIN", "STARTED", {})
            result = train(self.settings.dataset_path)
            outcome = result.get("outcome", "failed")
            metrics_snapshot = result.get("metrics", {})
            self._emit_event(session_id, event_id, "QUALITY_CHECK",
                             outcome.upper(), {"metrics": metrics_snapshot,
                                                "reason": result.get("reason", "")})
            if outcome == "promoted":
                self._emit_event(session_id, event_id, "PROMOTE", "OK",
                                 {"new_version": result.get("version")})
                self.state.update(model_version=result.get("version"))
            else:
                self._emit_event(session_id, event_id, "REJECT", outcome.upper(),
                                 {"reason": result.get("reason", "")})
            m.model_retrains.labels(outcome=outcome).inc()
        except Exception as e:  # noqa: BLE001
            log.exception("Retrain failed")
            self._emit_event(session_id, event_id, "ERROR", "RETRAIN_FAILED",
                             {"message": str(e)})
            m.model_retrains.labels(outcome="failed").inc()
        finally:
            if getattr(self, "_retrain_lock", None) is not None:
                with self._retrain_lock:
                    self._retrain_in_flight = False

    def _abstain(self, session: dict, data_sha: str | None, reason_code: str, reason: str) -> None:
        from nvda.api import metrics as m
        envelope = build_prediction_envelope(
            roll_no=self.settings.roll_no,
            session_id=session.get("session_id", ""),
            event_id=session.get("event_id", ""),
            as_of=session.get("as_of"),
            target_date=session.get("next_session"),
            probability_up=None, direction=None,
            model_version=None, model_sha256=None,
            trained_through=None, data_sha256=data_sha,
            drift_detected=False, status="ABSTAINED", reason_code=reason_code,
        )
        self._submit(envelope)
        self.state.update(last_event_id=session.get("event_id"), last_prediction=envelope,
                          last_action="ABSTAIN")
        self._emit_event(session.get("session_id", ""), session.get("event_id"),
                         "ABSTAIN", reason_code, {"reason": reason})
        m.predictions_total.labels(status="ABSTAINED").inc()

    def _emit_event(self, session_id: str, event_id: str | None, action: str,
                    outcome: str, details: dict[str, Any]) -> None:
        now = utc_now_iso()
        evidence_id = f"{event_id or 'session'}-{action.lower()}-{uuid.uuid4().hex[:6]}"
        envelope = build_agent_event(
            roll_no=self.settings.roll_no, session_id=session_id, event_id=event_id,
            evidence_id=evidence_id, timestamp_utc=now, action=action, outcome=outcome,
            model_version=self.state.snapshot().model_version, details=details,
        )
        self.events_log.append(envelope)
        try:
            if self.settings.market_api_url:
                status, body = self.client.post_agent_event(envelope)
                self.receipts_log.append({
                    "timestamp_utc": now, "payload": envelope,
                    "http_status": status, "receipt": body if status in (200, 201) else None,
                    "error": None if status in (200, 201) else body.get("message"),
                })
        except MarketAPIError as e:
            self.receipts_log.append({
                "timestamp_utc": now, "payload": envelope,
                "http_status": e.status, "receipt": None, "error": str(e),
            })
