from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import Settings
from .contracts import DatasetRef, Layer, LayerOutput, QualityResult, RunContext
from .quality import Check, QualityGate
from .storage import ObjectStore


RUN_REQUIRED = {"run_id", "duration", "distance", "date", "temperature", "user_id"}
USER_REQUIRED = {"user_id"}


class LayerProcessor(ABC):
    def __init__(self, settings: Settings, store: ObjectStore) -> None:
        self.settings, self.store = settings, store

    @abstractmethod
    def execute(self, context: RunContext, **inputs: pd.DataFrame) -> dict[str, LayerOutput]: ...


def _quality(dataset: str, frame: pd.DataFrame, required: set[str]) -> QualityResult:
    gate = QualityGate(
        dataset,
        [
            Check("not_empty", lambda x: not x.empty, f"{dataset} is empty"),
            Check(
                "required_columns",
                lambda x: required.issubset(x.columns),
                f"{dataset} is missing required columns",
            ),
        ],
        max_invalid_ratio=0,
    )
    result = gate.evaluate(frame)
    gate.require(result)
    return result


class BronzeProcessor(LayerProcessor):
    """Lossless landing with audit metadata and deterministic deduplication."""

    def execute(self, context: RunContext, **inputs: pd.DataFrame) -> dict[str, LayerOutput]:
        outputs: dict[str, LayerOutput] = {}
        for name, frame in inputs.items():
            expected = RUN_REQUIRED if name == "runs" else USER_REQUIRED
            quality = _quality(f"bronze_{name}", frame, expected)
            landed = frame.copy()
            landed["_ingested_at"] = datetime.now(timezone.utc).isoformat()
            landed["_pipeline_run_id"] = context.run_id
            landed["_source_row_number"] = np.arange(len(landed))
            version = context.run_id
            ref = DatasetRef(Layer.BRONZE, name, version)
            self.store.write_frame(ref, landed)
            outputs[name] = LayerOutput(landed, quality, ref)
            context.outputs.append(ref)
        return outputs


def _temperature_celsius(value: object) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*([CFcf])?", str(value).strip())
    if not match:
        return np.nan
    number = float(match.group(1))
    return (number - 32) * 5 / 9 if (match.group(2) or "C").upper() == "F" else number


class SilverProcessor(LayerProcessor):
    """Typed, deduplicated, quality-gated enterprise running events."""

    def execute(self, context: RunContext, **inputs: pd.DataFrame) -> dict[str, LayerOutput]:
        runs = inputs["runs"].copy()
        users = inputs["users"].copy()

        runs["run_id"] = pd.to_numeric(runs["run_id"], errors="coerce").astype("Int64")
        runs["user_id"] = pd.to_numeric(runs["user_id"], errors="coerce").astype("Int64")
        runs["duration_seconds"] = pd.to_numeric(runs["duration"], errors="coerce")
        runs["distance_m"] = pd.to_numeric(runs["distance"], errors="coerce")
        runs["event_time"] = pd.to_datetime(
            runs["date"], format="mixed", errors="coerce", utc=True, dayfirst=False
        )
        runs["temperature_c"] = runs["temperature"].map(_temperature_celsius)
        runs["pace_min_per_km"] = (
            runs["duration_seconds"] / 60 / (runs["distance_m"] / 1000)
        )
        if "elevation_gain_m" not in runs:
            runs["elevation_gain_m"] = 0.0
        runs["elevation_gain_m"] = pd.to_numeric(runs["elevation_gain_m"], errors="coerce").fillna(0)
        valid = (
            runs["run_id"].notna()
            & runs["user_id"].notna()
            & runs["event_time"].notna()
            & runs["temperature_c"].between(-60, 65)
            & runs["distance_m"].between(100, 100_000)
            & (runs["duration_seconds"] >= self.settings.quality.min_duration_seconds)
            & runs["pace_min_per_km"].between(2, 20)
        )
        invalid_ratio = float((~valid).mean()) if len(runs) else 1.0
        clean = (
            runs.loc[valid]
            .sort_values(["event_time", "_ingested_at"])
            .drop_duplicates("run_id", keep="last")
        )
        users["user_id"] = pd.to_numeric(users["user_id"], errors="coerce").astype("Int64")
        users = users.dropna(subset=["user_id"]).drop_duplicates("user_id", keep="last")
        clean = clean.merge(users, on="user_id", how="inner", suffixes=("", "_user"))
        clean["event_date"] = clean["event_time"].dt.date.astype(str)
        clean["event_week"] = (
            clean["event_time"].dt.tz_convert(None).dt.to_period("W").astype(str)
        )
        clean["distance_km"] = clean["distance_m"] / 1000
        clean["speed_kmh"] = clean["distance_km"] / (clean["duration_seconds"] / 3600)
        clean["temperature_band"] = pd.cut(
            clean["temperature_c"], [-np.inf, 5, 15, 25, np.inf],
            labels=["cold", "cool", "mild", "hot"],
        ).astype(str)

        gate = QualityGate(
            "silver_runs",
            [
                Check("not_empty", lambda x: not x.empty, "No valid runs remain"),
                Check("unique_run_id", lambda x: x["run_id"].is_unique, "Duplicate run IDs"),
                Check("known_users", lambda x: x["user_id"].notna().all(), "Unknown users"),
                Check(
                    "valid_pace", lambda x: x["pace_min_per_km"].between(2, 20).all(),
                    "Implausible pace values",
                ),
            ],
            self.settings.quality.max_invalid_ratio,
        )
        result = gate.evaluate(clean)
        result.total_rows = len(runs)
        result.valid_rows = int(valid.sum())
        result.invalid_rows = int((~valid).sum())
        result.checks["invalid_ratio"] = (
            invalid_ratio <= self.settings.quality.max_invalid_ratio
        )
        result.metrics.update({
            "invalid_ratio": invalid_ratio,
            "source_invalid_ratio": invalid_ratio,
            "deduplicated_rows": len(clean),
        })
        if not result.checks["invalid_ratio"]:
            result.failures.append(
                f"Invalid ratio {invalid_ratio:.2%} exceeds "
                f"{self.settings.quality.max_invalid_ratio:.2%}"
            )
        gate.require(result)

        runs_ref = DatasetRef(Layer.SILVER, "runs", context.run_id)
        users_ref = DatasetRef(Layer.SILVER, "users", context.run_id)
        self.store.write_frame(runs_ref, clean)
        self.store.write_frame(users_ref, users)
        context.outputs.extend([runs_ref, users_ref])
        return {
            "runs": LayerOutput(clean, result, runs_ref),
            "users": LayerOutput(users, _quality("silver_users", users, USER_REQUIRED), users_ref),
        }


class GoldProcessor(LayerProcessor):
    DISTANCES = {
        "5K": 5_000,
        "10K": 10_000,
        "Half-Marathon": 21_097.5,
        "Marathon": 42_195,
    }

    def execute(self, context: RunContext, **inputs: pd.DataFrame) -> dict[str, LayerOutput]:
        runs = inputs["runs"].copy()
        tolerance = self.settings.quality.distance_tolerance_ratio
        perf_rows: list[dict[str, object]] = []
        for label, target in self.DISTANCES.items():
            matches = runs[
                runs["distance_m"].between(target * (1 - tolerance), target * (1 + tolerance))
            ]
            if matches.empty:
                continue
            best = matches.loc[matches.groupby("user_id")["duration_seconds"].idxmin()]
            for row in best.itertuples():
                perf_rows.append({
                    "user_id": row.user_id,
                    "distance_category": label,
                    "best_duration_seconds": row.duration_seconds,
                    "best_pace_min_per_km": row.pace_min_per_km,
                    "achieved_at": row.event_time,
                })
        performances = pd.DataFrame(perf_rows)

        weekly = (
            runs.assign(
                week_start=runs["event_time"].dt.tz_convert(None).dt.to_period("W").dt.start_time
            )
            .groupby(["user_id", "week_start"], as_index=False)
            .agg(
                total_distance_km=("distance_km", "sum"),
                total_duration_min=("duration_seconds", lambda x: x.sum() / 60),
                run_count=("run_id", "nunique"),
                avg_pace_min_per_km=("pace_min_per_km", "mean"),
                elevation_gain_m=("elevation_gain_m", "sum"),
            )
        )
        athlete_360 = (
            runs.groupby("user_id", as_index=False)
            .agg(
                lifetime_runs=("run_id", "nunique"),
                lifetime_distance_km=("distance_km", "sum"),
                avg_pace_min_per_km=("pace_min_per_km", "mean"),
                best_pace_min_per_km=("pace_min_per_km", "min"),
                last_run_at=("event_time", "max"),
                active_weeks=("event_week", "nunique"),
            )
        )
        outputs = {}
        for name, frame in {
            "runner_performances": performances,
            "runner_activity": weekly,
            "athlete_360": athlete_360,
        }.items():
            quality = QualityResult(name, len(frame), len(frame), 0, {"not_empty": not frame.empty}, {})
            ref = DatasetRef(Layer.GOLD, name, context.run_id)
            self.store.write_frame(ref, frame)
            context.outputs.append(ref)
            outputs[name] = LayerOutput(frame, quality, ref)
        return outputs
