from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate(output: Path, athletes: int = 24, runs_per_athlete: int = 30, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    users = pd.DataFrame({
        "user_id": np.arange(1, athletes + 1),
        "experience_level": rng.choice(["beginner", "intermediate", "advanced"], athletes),
        "home_city": rng.choice(["Bengaluru", "Mumbai", "Delhi", "Chennai"], athletes),
    })
    records = []
    distances = np.array([5_000, 10_000, 21_097.5, 42_195])
    for user in users.itertuples():
        ability_band = {"beginner": (6.4, 7.5), "intermediate": (5.1, 6.4), "advanced": (3.8, 5.1)}
        ability = rng.uniform(*ability_band[user.experience_level])
        for index in range(runs_per_athlete):
            distance = float(rng.choice(distances) * rng.uniform(0.985, 1.015))
            temperature = rng.uniform(8, 35)
            elevation = max(0, rng.normal(90, 60))
            improvement = max(0.78, 1 - index * rng.uniform(0.002, 0.007))
            pace = ability * improvement + max(temperature - 23, 0) * 0.025 + elevation / 2500
            pace += rng.normal(0, 0.18)
            duration = pace * (distance / 1000) * 60
            date = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(
                days=int(index * 5 + rng.integers(0, 4))
            )
            temp_value = (
                f"{temperature:.1f}C" if rng.random() > 0.25
                else f"{temperature * 9 / 5 + 32:.1f}F"
            )
            records.append({
                "run_id": user.user_id * 100_000 + index,
                "duration": round(duration, 1),
                "distance": round(distance, 1),
                "date": date.isoformat() if rng.random() > 0.2 else date.strftime("%m/%d/%Y"),
                "location": "12.9716,77.5946",
                "temperature": temp_value,
                "elevation_gain_m": round(elevation, 1),
                "user_id": user.user_id,
            })
    runs = pd.DataFrame(records)
    # Deliberate quality edge cases to exercise quarantine logic.
    runs.loc[0, "duration"] = 120
    runs.loc[1, "temperature"] = "unknown"
    runs.loc[2, "date"] = "not-a-date"
    users.to_csv(output / "users.csv", index=False)
    runs.to_csv(output / "runs.csv", index=False)
