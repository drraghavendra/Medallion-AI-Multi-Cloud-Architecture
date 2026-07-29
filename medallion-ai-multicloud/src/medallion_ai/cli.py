from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from .config import Settings
from .pipeline import MedallionPipeline
from .sample_data import generate


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="medallion-ai")
    root.add_argument("--config", default="config/default.yaml")
    sub = root.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("generate-demo")
    demo.add_argument("--output", default="data/source")
    demo.add_argument("--athletes", type=int, default=24)
    demo.add_argument("--runs-per-athlete", type=int, default=30)
    run = sub.add_parser("run")
    run.add_argument("--runs", default="data/source/runs.csv")
    run.add_argument("--users", default="data/source/users.csv")
    return root


def main() -> None:
    args = parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "generate-demo":
        generate(Path(args.output), args.athletes, args.runs_per_athlete)
        print(f"Demo data written to {args.output}")
        return
    settings = Settings.from_yaml(args.config)
    manifest = MedallionPipeline(settings).run(
        pd.read_csv(args.runs), pd.read_csv(args.users)
    )
    print(json.dumps({
        "run_id": manifest["run_id"],
        "provider": manifest["provider"],
        "model_metrics": manifest["model_metrics"],
        "drift": manifest["drift"],
    }, indent=2))


if __name__ == "__main__":
    main()

