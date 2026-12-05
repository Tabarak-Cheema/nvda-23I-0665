"""Thin authenticated client for the instructor's central API."""
from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from nvda.config import get_settings

log = logging.getLogger(__name__)


class MarketAPIError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class MarketAPIClient:
    """GET /v1/session, GET /v1/bars, POST /v1/predictions, POST /v1/agent-events.

    All POSTs are idempotent-safe at the application layer (receipts persisted
    before send). Transient errors are retried within reason; 4xx are surfaced.
    """

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 10.0,
    ):
        settings = get_settings()
        self.base_url = (base_url or settings.market_api_url).rstrip("/")
        self.token = token or settings.market_api_token
        self.timeout = timeout
        self._client: httpx.Client | None = None

    def _headers(self, content_json: bool = False) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.token}"}
        if content_json:
            h["Content-Type"] = "application/json"
        return h

    def _c(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # --- GETs ---

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(multiplier=0.5, max=4.0),
        retry=retry_if_exception_type((httpx.TransportError, httpx.TimeoutException)),
    )
    def get_session(self) -> dict[str, Any]:
        r = self._c().get("/v1/session", headers=self._headers())
        return self._handle(r)

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(multiplier=0.5, max=4.0),
        retry=retry_if_exception_type((httpx.TransportError, httpx.TimeoutException)),
    )
    def get_bars(self, limit: int = 750) -> dict[str, Any]:
        r = self._c().get("/v1/bars", params={"limit": limit}, headers=self._headers())
        return self._handle(r)

    # --- POSTs ---

    def post_prediction(self, envelope: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        r = self._c().post("/v1/predictions", headers=self._headers(True), json=envelope)
        return r.status_code, self._json_or_err(r)

    def post_agent_event(self, envelope: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        r = self._c().post("/v1/agent-events", headers=self._headers(True), json=envelope)
        return r.status_code, self._json_or_err(r)

    # --- helpers ---

    def _handle(self, r: httpx.Response) -> dict[str, Any]:
        if r.status_code >= 400:
            raise MarketAPIError(f"{r.status_code}: {r.text[:200]}", r.status_code)
        return r.json()

    @staticmethod
    def _json_or_err(r: httpx.Response) -> dict[str, Any]:
        try:
            return r.json()
        except ValueError:
            return {"raw": r.text[:500]}
