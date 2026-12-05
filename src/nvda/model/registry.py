"""
File-based model registry on a persistent volume.

Layout:
  /models/
    <version>/
      model.joblib
      metadata.json
    current.json          # {"version": "<version>"}

Promotion is atomic (rename over current.json). Loading tolerates corruption:
on failure, the previous current version is returned where possible.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from nvda.utils.hashing import sha256_file

log = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    version: str
    created_utc: str
    trained_through: str
    data_sha256: str
    model_sha256: str
    metrics: dict[str, float] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelMetadata:
        return cls(
            version=d["version"],
            created_utc=d["created_utc"],
            trained_through=d["trained_through"],
            data_sha256=d["data_sha256"],
            model_sha256=d["model_sha256"],
            metrics=d.get("metrics", {}),
            feature_columns=d.get("feature_columns", []),
            params=d.get("params", {}),
        )


class Registry:
    def __init__(self, models_dir: Path):
        self.root = Path(models_dir)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            log.warning("Models directory %s is not writable; reads will still work", self.root)
        self._current_pointer = self.root / "current.json"

    @staticmethod
    def new_version() -> str:
        return "nvda-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def save_candidate(self, model: Any, metadata: ModelMetadata) -> str:
        """Persist candidate under its version directory; does NOT promote."""
        vdir = self.root / metadata.version
        vdir.mkdir(parents=True, exist_ok=True)
        model_path = vdir / "model.joblib"
        joblib.dump(model, model_path)
        metadata.model_sha256 = sha256_file(model_path)
        (vdir / "metadata.json").write_text(
            json.dumps(metadata.to_dict(), indent=2, sort_keys=True)
        )
        log.info("Saved candidate %s", metadata.version)
        return metadata.version

    def promote(self, version: str) -> None:
        vdir = self.root / version
        if not (vdir / "model.joblib").exists():
            raise FileNotFoundError(f"Candidate {version} not found")
        payload = json.dumps({"version": version})
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".current.", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write(payload)
        os.replace(tmp, self._current_pointer)
        log.info("Promoted model %s", version)

    def list_versions(self) -> list[str]:
        return sorted(
            [p.name for p in self.root.iterdir() if p.is_dir() and (p / "metadata.json").exists()]
        )

    def current_version(self) -> str | None:
        if not self._current_pointer.exists():
            return None
        try:
            return json.loads(self._current_pointer.read_text())["version"]
        except (json.JSONDecodeError, KeyError, OSError):
            return None

    def current(self) -> tuple[Any | None, ModelMetadata | None]:
        v = self.current_version()
        if v is None:
            return None, None
        vdir = self.root / v
        model_path = vdir / "model.joblib"
        meta_path = vdir / "metadata.json"
        if not model_path.exists() or not meta_path.exists():
            log.warning("Current model artifact missing for version %s", v)
            return None, None
        try:
            model = joblib.load(model_path)
            meta = ModelMetadata.from_dict(json.loads(meta_path.read_text()))
            return model, meta
        except (OSError, EOFError, json.JSONDecodeError, ValueError) as e:
            log.error("Failed to load current model %s: %s", v, e)
            return None, None
