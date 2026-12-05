"""Direct Slack webhook poster.

Used as a fallback alert channel in deployments where Alertmanager is not
present (e.g. Render free tier). In the local Docker Compose stack the
Prometheus -> Alertmanager -> Slack path is still the primary route; this
module is additive, never a replacement.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)


def post_message(webhook_url: str, text: str, blocks: list[dict[str, Any]] | None = None,
                 timeout: float = 5.0) -> tuple[int, str]:
    """POST a message to a Slack incoming webhook. Returns (status, body)."""
    if not webhook_url:
        return 0, "no webhook configured"
    payload: dict[str, Any] = {"text": text}
    if blocks:
        payload["blocks"] = blocks
    try:
        r = httpx.post(webhook_url, content=json.dumps(payload),
                       headers={"Content-Type": "application/json"},
                       timeout=timeout)
        return r.status_code, r.text[:200]
    except (httpx.HTTPError, httpx.TransportError) as e:
        log.warning("Slack webhook POST failed: %s", e)
        return -1, str(e)
