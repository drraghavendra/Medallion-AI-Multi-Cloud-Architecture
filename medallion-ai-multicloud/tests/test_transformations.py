import pandas as pd

from medallion_ai.layers import _temperature_celsius
from medallion_ai.ml import DriftMonitor


def test_temperature_conversion() -> None:
    assert round(_temperature_celsius("68F"), 2) == 20.0
    assert _temperature_celsius("20C") == 20.0


def test_psi_is_zero_for_identical_samples() -> None:
    series = pd.Series(range(100))
    assert DriftMonitor.population_stability_index(series, series) == 0.0

