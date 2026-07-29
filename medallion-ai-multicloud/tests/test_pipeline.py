from pathlib import Path

import pandas as pd

from medallion_ai.config import Settings
from medallion_ai.pipeline import MedallionPipeline
from medallion_ai.sample_data import generate


def test_end_to_end(tmp_path: Path) -> None:
    source = tmp_path / "source"
    generate(source, athletes=8, runs_per_athlete=12)
    settings = Settings(
        data_root=tmp_path / "lake",
        model_root=tmp_path / "models",
        report_root=tmp_path / "reports",
        ml={"min_training_rows": 40},
    )
    result = MedallionPipeline(settings).run(
        pd.read_csv(source / "runs.csv"), pd.read_csv(source / "users.csv")
    )
    assert result["quality"]["silver_runs"]["passed"]
    assert result["model_metrics"]["anomaly_rate"] > 0
    assert any("gold/scored_runs" in item for item in result["outputs"])

