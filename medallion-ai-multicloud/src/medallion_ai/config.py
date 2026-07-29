from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class Provider(StrEnum):
    LOCAL = "local"
    AWS = "aws"
    AZURE = "azure"
    GCP = "gcp"


class QualityConfig(BaseModel):
    max_invalid_ratio: float = Field(default=0.08, ge=0, le=1)
    min_duration_seconds: int = Field(default=300, gt=0)
    marathon_distance_m: float = Field(default=42195, gt=0)
    distance_tolerance_ratio: float = Field(default=0.03, gt=0, lt=0.25)


class MLConfig(BaseModel):
    min_training_rows: int = Field(default=60, ge=20)
    anomaly_contamination: float = Field(default=0.03, gt=0, lt=0.5)
    test_fraction: float = Field(default=0.25, gt=0.05, lt=0.5)
    drift_psi_threshold: float = Field(default=0.20, gt=0)


class CloudConfig(BaseModel):
    bucket_or_container: str = ""
    prefix: str = "medallion-running"
    azure_account_url: str = ""


class Settings(BaseModel):
    environment: str = "local"
    provider: Provider = Provider.LOCAL
    data_root: Path = Path("data")
    model_root: Path = Path("artifacts/models")
    report_root: Path = Path("artifacts/reports")
    random_seed: int = 42
    quality: QualityConfig = QualityConfig()
    ml: MLConfig = MLConfig()
    cloud: CloudConfig = CloudConfig()

    @model_validator(mode="after")
    def validate_cloud(self) -> "Settings":
        if self.provider != Provider.LOCAL and not self.cloud.bucket_or_container:
            raise ValueError("cloud.bucket_or_container is required for cloud providers")
        if self.provider == Provider.AZURE and not self.cloud.azure_account_url:
            raise ValueError("cloud.azure_account_url is required for Azure")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Settings":
        with Path(path).open(encoding="utf-8") as stream:
            payload: dict[str, Any] = yaml.safe_load(stream) or {}
        return cls.model_validate(payload)

