"""
First-boot training:

If no model has been promoted yet and the dataset is reachable, launch a
background training run so /ready becomes healthy without the operator
needing to shell into the container. The agent loop and API remain
responsive while training runs.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from nvda.config import Settings
from nvda.model.registry import Registry

log = logging.getLogger(__name__)


def needs_bootstrap(settings: Settings) -> tuple[bool, str]:
    registry = Registry(settings.models_path)
    if registry.current_version() is not None:
        return False, "model already promoted"
    if not Path(settings.dataset_path).exists():
        return False, f"dataset not found at {settings.dataset_path}"
    return True, "no promoted model; dataset available"


def launch_bootstrap(settings: Settings) -> threading.Thread | None:
    ok, reason = needs_bootstrap(settings)
    log.info("Bootstrap check: %s (%s)", ok, reason)
    if not ok:
        return None

    def _run() -> None:
        from nvda.api import metrics as m
        from nvda.model.train import train
        m.bootstrap_training_state.set(1)
        try:
            result = train(Path(settings.dataset_path))
            log.info("Bootstrap training complete: %s", result["outcome"])
            m.model_retrains.labels(outcome=result["outcome"]).inc()
        except Exception:
            log.exception("Bootstrap training failed")
            m.model_retrains.labels(outcome="failed").inc()
        finally:
            m.bootstrap_training_state.set(0)

    t = threading.Thread(target=_run, name="nvda-bootstrap-train", daemon=True)
    t.start()
    log.info("Bootstrap training started in background")
    return t
