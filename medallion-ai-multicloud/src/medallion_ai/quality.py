from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from .contracts import QualityGateError, QualityResult


@dataclass(frozen=True)
class Check:
    name: str
    predicate: Callable[[pd.DataFrame], bool]
    message: str


class QualityGate:
    def __init__(self, dataset: str, checks: list[Check], max_invalid_ratio: float) -> None:
        self.dataset = dataset
        self.checks = checks
        self.max_invalid_ratio = max_invalid_ratio

    def evaluate(self, frame: pd.DataFrame, valid_mask: pd.Series | None = None) -> QualityResult:
        mask = valid_mask if valid_mask is not None else pd.Series(True, index=frame.index)
        invalid = int((~mask).sum())
        total = len(frame)
        ratio = invalid / max(total, 1)
        check_results = {c.name: bool(c.predicate(frame)) for c in self.checks}
        check_results["invalid_ratio"] = ratio <= self.max_invalid_ratio
        failures = [c.message for c in self.checks if not check_results[c.name]]
        if not check_results["invalid_ratio"]:
            failures.append(
                f"Invalid ratio {ratio:.2%} exceeds {self.max_invalid_ratio:.2%}"
            )
        return QualityResult(
            dataset=self.dataset,
            total_rows=total,
            valid_rows=total - invalid,
            invalid_rows=invalid,
            checks=check_results,
            metrics={"invalid_ratio": ratio},
            failures=failures,
        )

    @staticmethod
    def require(result: QualityResult) -> None:
        if not result.passed:
            raise QualityGateError("; ".join(result.failures))

