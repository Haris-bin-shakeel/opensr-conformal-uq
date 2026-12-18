"""Synthetic empirical-mask checks; no real data or HR images."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "empirical_mask.py"
spec = importlib.util.spec_from_file_location("empirical_mask", MODULE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_threshold_and_distinct_denominators():
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    failures = np.array([False, True, True, False])
    result = m.fit_empirical_threshold(scores, failures, 0.5)
    assert result["threshold"] == 0.2
    assert result["formal_guarantee"] is False
    assert result["calibration_metrics"] == {
        "total_pixels": 4,
        "failure_pixels": 2,
        "trusted_pixels": 2,
        "trusted_failure_pixels": 1,
        "missed_failure_fnr": 0.5,
        "trusted_area": 0.5,
        "trusted_failure_fraction": 0.5,
    }


def test_ties_and_trust_none():
    scores = np.array([0.1, 0.2, 0.2, 0.3])
    failures = np.array([True, True, True, False])
    result = m.fit_empirical_threshold(scores, failures, 0.0)
    assert result["threshold"] is None
    assert not m.apply_threshold(scores, result["threshold"]).any()
    assert result["calibration_metrics"]["missed_failure_fnr"] == 0
    assert result["calibration_metrics"]["trusted_failure_fraction"] is None

    result = m.fit_empirical_threshold(scores, failures, 1.0)
    assert result["threshold"] == 0.3
    assert result["calibration_metrics"]["trusted_area"] == 1.0


def test_tie_group_cannot_be_split():
    scores = np.array([0.1, 0.2, 0.2, 0.3])
    failures = np.array([False, True, True, False])
    result = m.fit_empirical_threshold(scores, failures, 0.5)
    assert result["threshold"] == 0.1
    assert result["calibration_metrics"]["trusted_pixels"] == 1


def test_invalid_and_undefined_inputs():
    with pytest.raises(ValueError):
        m.fit_empirical_threshold([0.1, 0.2], np.array([False, False]), 0.1)
    with pytest.raises(ValueError):
        m.fit_empirical_threshold([0.1, float("nan")], np.array([True, False]), 0.1)
    with pytest.raises(ValueError):
        m.fit_empirical_threshold([0.1, 0.2], [1, 0], 0.1)
    with pytest.raises(ValueError):
        m.fit_empirical_threshold([0.1], np.array([True]), 1.1)

    metrics = m.evaluate_mask([0.1], np.array([False]), None)
    assert metrics["missed_failure_fnr"] is None
    assert metrics["trusted_failure_fraction"] is None
