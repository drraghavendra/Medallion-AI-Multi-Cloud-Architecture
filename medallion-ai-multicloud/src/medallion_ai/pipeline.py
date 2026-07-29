from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Settings
from .contracts import DatasetRef, Layer, RunContext
from .layers import BronzeProcessor, GoldProcessor, SilverProcessor
from .ml import DriftMonitor, InsightCopilot, RunnerIntelligence
from .storage import ObjectStore, build_store

LOG = logging.getLogger(__name__)


class MedallionPipeline:
    def __init__(self, settings: Settings, store: ObjectStore | None = None) -> None:
        self.settings = settings
        self.store = store or build_store(settings)
        self.bronze = BronzeProcessor(settings, self.store)
        self.silver = SilverProcessor(settings, self.store)
        self.gold = GoldProcessor(settings, self.store)
        self.intelligence = RunnerIntelligence(settings)
        self.drift = DriftMonitor()
        self.copilot = InsightCopilot()

    @staticmethod
    def _run_id(runs: pd.DataFrame, users: pd.DataFrame) -> str:
        digest = hashlib.sha256()
        digest.update(pd.util.hash_pandas_object(runs, index=True).values.tobytes())
        digest.update(pd.util.hash_pandas_object(users, index=True).values.tobytes())
        return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + digest.hexdigest()[:10]

    def run(self, runs: pd.DataFrame, users: pd.DataFrame) -> dict[str, Any]:
        context = RunContext(run_id=self._run_id(runs, users))
        LOG.info("pipeline_started", extra={"run_id": context.run_id})
        bronze = self.bronze.execute(context, runs=runs, users=users)
        silver = self.silver.execute(
            context, runs=bronze["runs"].frame, users=bronze["users"].frame
        )
        gold = self.gold.execute(context, runs=silver["runs"].frame, users=silver["users"].frame)

        ml = self.intelligence.train_and_score(silver["runs"].frame, context.run_id)
        ml_ref = DatasetRef(Layer.GOLD, "scored_runs", context.run_id)
        self.store.write_frame(ml_ref, ml.scored_runs)
        context.outputs.append(ml_ref)
        drift = self.drift.report(
            ml.scored_runs, threshold=self.settings.ml.drift_psi_threshold
        )
        insights = self.copilot.generate(
            ml.scored_runs, gold["runner_activity"].frame, ml.metrics
        )
        manifest = {
            "run_id": context.run_id,
            "provider": self.settings.provider.value,
            "started_at": context.started_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "outputs": [ref.key for ref in context.outputs],
            "quality": {
                "bronze_runs": bronze["runs"].quality.as_dict(),
                "silver_runs": silver["runs"].quality.as_dict(),
            },
            "model_metrics": ml.metrics,
            "drift": drift,
            "insights": insights,
        }
        self.store.write_json(f"manifests/{context.run_id}.json", manifest)
        self.settings.report_root.mkdir(parents=True, exist_ok=True)
        local_report = self.settings.report_root / f"run_{context.run_id}.json"
        local_report.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        LOG.info("pipeline_completed", extra={"run_id": context.run_id})
        return manifest

