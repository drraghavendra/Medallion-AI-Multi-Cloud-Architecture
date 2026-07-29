from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Settings


FEATURES = [
    "distance_km", "temperature_c", "elevation_gain_m", "user_id",
    "experience_level", "temperature_band", "day_of_week", "month",
]


@dataclass
class ModelResult:
    scored_runs: pd.DataFrame
    metrics: dict[str, float]
    model_path: Path | None


class RunnerIntelligence:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.model_root.mkdir(parents=True, exist_ok=True)

    def _features(self, runs: pd.DataFrame) -> pd.DataFrame:
        x = runs.copy()
        x["day_of_week"] = x["event_time"].dt.dayofweek
        x["month"] = x["event_time"].dt.month
        x["user_id"] = x["user_id"].astype(str)
        return x

    def train_and_score(self, runs: pd.DataFrame, version: str) -> ModelResult:
        frame = self._features(runs)
        numeric = ["distance_km", "temperature_c", "elevation_gain_m", "day_of_week", "month"]
        categorical = ["user_id", "experience_level", "temperature_band"]
        prep = ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical),
        ])
        model = Pipeline([
            ("features", prep),
            ("regressor", HistGradientBoostingRegressor(
                max_iter=220, learning_rate=0.055, max_leaf_nodes=24,
                l2_regularization=0.5, random_state=self.settings.random_seed,
            )),
        ])
        metrics: dict[str, float] = {}
        model_path: Path | None = None
        if len(frame) >= self.settings.ml.min_training_rows and frame["user_id"].nunique() >= 2:
            split = GroupShuffleSplit(
                n_splits=1,
                test_size=self.settings.ml.test_fraction,
                random_state=self.settings.random_seed,
            )
            train_idx, test_idx = next(split.split(frame, groups=frame["user_id"]))
            model.fit(frame.iloc[train_idx][FEATURES], frame.iloc[train_idx]["pace_min_per_km"])
            predicted = model.predict(frame.iloc[test_idx][FEATURES])
            truth = frame.iloc[test_idx]["pace_min_per_km"]
            metrics = {
                "pace_mae_min_per_km": float(mean_absolute_error(truth, predicted)),
                "pace_r2": float(r2_score(truth, predicted)),
                "training_rows": float(len(train_idx)),
                "test_rows": float(len(test_idx)),
            }
            model.fit(frame[FEATURES], frame["pace_min_per_km"])
            frame["predicted_pace_min_per_km"] = model.predict(frame[FEATURES])
            frame["pace_residual"] = frame["pace_min_per_km"] - frame["predicted_pace_min_per_km"]
            model_path = self.settings.model_root / f"pace_model_{version}.joblib"
            joblib.dump(model, model_path)
        else:
            baseline = frame.groupby("user_id")["pace_min_per_km"].transform("median")
            frame["predicted_pace_min_per_km"] = baseline.fillna(frame["pace_min_per_km"].median())
            frame["pace_residual"] = frame["pace_min_per_km"] - frame["predicted_pace_min_per_km"]
            metrics = {"training_rows": 0.0, "fallback_baseline": 1.0}

        anomaly_features = frame[
            ["pace_min_per_km", "distance_km", "temperature_c", "elevation_gain_m"]
        ].replace([np.inf, -np.inf], np.nan).fillna(0)
        detector = IsolationForest(
            n_estimators=250,
            contamination=self.settings.ml.anomaly_contamination,
            random_state=self.settings.random_seed,
            n_jobs=-1,
        )
        frame["anomaly_label"] = detector.fit_predict(anomaly_features)
        frame["anomaly_score"] = -detector.score_samples(anomaly_features)
        frame["is_anomaly"] = frame["anomaly_label"].eq(-1)
        metrics["anomaly_rate"] = float(frame["is_anomaly"].mean())
        return ModelResult(frame, metrics, model_path)


class DriftMonitor:
    @staticmethod
    def population_stability_index(
        baseline: pd.Series, current: pd.Series, bins: int = 10
    ) -> float:
        base = baseline.dropna().astype(float)
        curr = current.dropna().astype(float)
        if base.empty or curr.empty:
            return 0.0
        edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        base_hist, _ = np.histogram(base, bins=edges)
        curr_hist, _ = np.histogram(curr, bins=edges)
        b = np.clip(base_hist / max(base_hist.sum(), 1), 1e-6, None)
        c = np.clip(curr_hist / max(curr_hist.sum(), 1), 1e-6, None)
        return float(np.sum((c - b) * np.log(c / b)))

    def report(self, runs: pd.DataFrame, threshold: float) -> dict[str, Any]:
        ordered = runs.sort_values("event_time")
        midpoint = max(len(ordered) // 2, 1)
        baseline, current = ordered.iloc[:midpoint], ordered.iloc[midpoint:]
        features = ["pace_min_per_km", "distance_km", "temperature_c"]
        psi = {f: self.population_stability_index(baseline[f], current[f]) for f in features}
        return {
            "psi": psi,
            "threshold": threshold,
            "drift_detected": any(value >= threshold for value in psi.values()),
        }


class InsightCopilot:
    """Deterministic AI-style narrative generator; safe without an external LLM."""

    def generate(
        self, scored: pd.DataFrame, weekly: pd.DataFrame, metrics: dict[str, float]
    ) -> dict[str, Any]:
        fastest = scored.loc[scored.groupby("user_id")["pace_min_per_km"].idxmin()]
        latest_week = weekly["week_start"].max() if not weekly.empty else None
        leaders = (
            weekly[weekly["week_start"].eq(latest_week)]
            .nlargest(3, "total_distance_km")
            if latest_week is not None else weekly.head(0)
        )
        findings = [
            f"Processed {len(scored):,} trusted runs for {scored['user_id'].nunique():,} athletes.",
            f"Detected {int(scored['is_anomaly'].sum()):,} unusual sessions requiring review.",
        ]
        if "pace_mae_min_per_km" in metrics:
            findings.append(
                f"The pace model's holdout MAE is {metrics['pace_mae_min_per_km']:.2f} "
                "minutes per kilometre."
            )
        recommendations = []
        for row in leaders.itertuples():
            recommendations.append(
                f"Athlete {row.user_id}: maintain load near {row.total_distance_km:.1f} km/week "
                "unless recovery or injury signals indicate otherwise."
            )
        return {
            "executive_summary": " ".join(findings),
            "weekly_leaders": leaders.to_dict(orient="records"),
            "personal_bests": fastest[
                ["user_id", "event_time", "distance_km", "pace_min_per_km"]
            ].to_dict(orient="records"),
            "recommendations": recommendations,
            "safety_note": (
                "Training recommendations are analytical signals, not medical advice. "
                "Human review is required for injury, health, or competition decisions."
            ),
        }
