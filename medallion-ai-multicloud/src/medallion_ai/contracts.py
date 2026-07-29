from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

import pandas as pd


class Layer(StrEnum):
    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"


class PipelineError(RuntimeError):
    """Base pipeline failure."""


class QualityGateError(PipelineError):
    """Raised when a dataset violates a promotion contract."""


@dataclass(frozen=True)
class DatasetRef:
    layer: Layer
    name: str
    version: str

    @property
    def key(self) -> str:
        return f"{self.layer.value}/{self.name}/{self.version}.csv"


@dataclass
class QualityResult:
    dataset: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    checks: dict[str, bool]
    metrics: dict[str, float]
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "invalid_rows": self.invalid_rows,
            "passed": self.passed,
            "checks": self.checks,
            "metrics": self.metrics,
            "failures": self.failures,
        }


@dataclass
class RunContext:
    run_id: str
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    input_fingerprints: dict[str, str] = field(default_factory=dict)
    outputs: list[DatasetRef] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class LayerOutput:
    frame: pd.DataFrame
    quality: QualityResult
    ref: DatasetRef

