"""Persistent agent state: last event, last prediction, receipts."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any


@dataclass
class AgentState:
    roll_no: str = ""
    last_event_id: str | None = None
    last_session_id: str | None = None
    state: str = "IDLE"
    last_action: str | None = None
    model_version: str | None = None
    drift_detected: bool = False
    last_receipt_id: str | None = None
    last_prediction: dict[str, Any] | None = None
    processed_events: list[str] = field(default_factory=list)  # dedupe

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StateStore:
    """File-backed state store with atomic writes."""

    def __init__(self, path: Path, roll_no: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.state = AgentState(**{**AgentState().to_dict(), **data})
        else:
            self.state = AgentState(roll_no=roll_no)
            self._flush()

    def update(self, **kwargs) -> AgentState:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self.state, k, v)
            self._flush()
            return self.state

    def mark_processed(self, event_id: str) -> None:
        with self._lock:
            if event_id not in self.state.processed_events:
                self.state.processed_events.append(event_id)
                # cap history to avoid unbounded growth
                self.state.processed_events = self.state.processed_events[-500:]
                self._flush()

    def already_processed(self, event_id: str) -> bool:
        return event_id in self.state.processed_events

    def snapshot(self) -> AgentState:
        with self._lock:
            return AgentState(**self.state.to_dict())

    def _flush(self) -> None:
        payload = json.dumps(self.state.to_dict(), indent=2, sort_keys=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".state.", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write(payload)
        os.replace(tmp, self.path)
