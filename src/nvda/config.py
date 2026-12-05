"""Runtime configuration. All values loaded from environment / .env."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Service settings; see .env.example for canonical list."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Identity
    roll_no: str = Field("23I-0665", alias="ROLL_NO")

    # Operating mode
    data_mode: Literal["offline", "replay"] = Field("offline", alias="DATA_MODE")

    # Data
    dataset_path: Path = Field(Path("/data/nvda.csv"), alias="DATASET_PATH")

    # Central API (replay)
    market_api_url: str = Field("", alias="MARKET_API_URL")
    market_api_token: str = Field("", alias="MARKET_API_TOKEN")
    session_id: str = Field("", alias="SESSION_ID")

    # Polling
    poll_seconds: int = Field(5, alias="POLL_SECONDS")
    bars_limit: int = Field(750, alias="BARS_LIMIT")

    # Evidence
    evidence_path: Path = Field(Path("/evidence"), alias="EVIDENCE_PATH")

    # Models (serving registry on disk)
    models_path: Path = Field(Path("/models"), alias="MODELS_PATH")

    # Alerting
    slack_webhook_url: str = Field("", alias="SLACK_WEBHOOK_URL")

    # Drift + quality gates
    drift_psi_threshold: float = Field(0.20, alias="DRIFT_PSI_THRESHOLD")
    drift_min_samples: int = Field(60, alias="DRIFT_MIN_SAMPLES")
    min_data_quality_rate: float = Field(0.80, alias="MIN_DATA_QUALITY_RATE")
    quality_min_balanced_accuracy: float = Field(0.51, alias="QUALITY_MIN_BALANCED_ACCURACY")
    quality_min_brier_improvement: float = Field(0.00, alias="QUALITY_MIN_BRIER_IMPROVEMENT")
    retrain_min_new_labels: int = Field(20, alias="RETRAIN_MIN_NEW_LABELS")

    # MLflow
    mlflow_tracking_uri: str = Field("sqlite:///./mlruns/mlflow.db", alias="MLFLOW_TRACKING_URI")
    mlflow_experiment: str = Field("nvda-direction", alias="MLFLOW_EXPERIMENT")

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        for p in (_settings.evidence_path, _settings.models_path):
            try:
                p.mkdir(parents=True, exist_ok=True)
            except (PermissionError, OSError):
                pass
    return _settings
