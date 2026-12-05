"""Drift detection must catch a shifted market and stay quiet on normal data."""
import pytest

from monitoring.drift_check import drift_report, load_data, simulated_drift


@pytest.fixture(scope="module")
def df():
    return load_data()


def test_simulated_drift_detected(df):
    s = drift_report(df[df["split"] == "train"], simulated_drift(df), "pytest_simulated")
    assert s["retrain_recommended"] is True
    assert {"size_sqft", "property_type"} <= set(s["features_drifted"])


def test_test_months_no_drift(df):
    s = drift_report(df[df["split"] == "train"], df[df["split"] == "test"], "pytest_test")
    assert s["retrain_recommended"] is False
