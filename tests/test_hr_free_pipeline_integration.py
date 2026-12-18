"""Synthetic integration checks; no formal risk or deployment guarantee."""
import json

import numpy as np
import pytest
import torch

from empirical_mask import apply_threshold, evaluate_mask, fit_empirical_threshold
from hr_free_inference import generate_and_summarize


def generator_from_amplitudes(amplitudes):
    # Synthetic generator uses only its LR input and pass index.
    scale = torch.tensor(amplitudes, dtype=torch.float32).unsqueeze(0)

    def generator(lr, index):
        sign = -1.0 if index == 0 else 1.0
        return lr + sign * scale

    return generator


def test_offline_fit_then_frozen_threshold_without_reference():
    lr = torch.zeros((1, 2, 2), dtype=torch.float32)

    # Offline development/calibration: synthetic labels are available here.
    calibration = generate_and_summarize(
        lr, generator_from_amplitudes([[0.1, 0.2], [0.3, 0.4]]), 2
    )
    scores = calibration["sigma_raw"].numpy()
    failures = np.array([[True, False], [True, False]], dtype=bool)

    fitted = fit_empirical_threshold(scores, failures, alpha=0.5)
    metrics = fitted["calibration_metrics"]

    assert fitted["formal_guarantee"] is False
    assert metrics["failure_pixels"] == 2
    assert metrics["trusted_pixels"] == 2
    assert metrics["trusted_failure_pixels"] == 1
    assert metrics["missed_failure_fnr"] == pytest.approx(0.5)
    assert metrics["trusted_area"] == pytest.approx(0.5)

    # Serialize the fitted threshold as a simple deployable value.
    frozen = json.loads(json.dumps({"threshold": fitted["threshold"]}))

    # Inference/application below receives no labels or HR tensor.
    deployment = generate_and_summarize(
        lr, generator_from_amplitudes([[0.05, 0.25], [0.35, 0.45]]), 2
    )
    trusted = apply_threshold(
        deployment["sigma_raw"].numpy(), frozen["threshold"]
    )

    assert np.array_equal(
        trusted, np.array([[True, False], [False, False]], dtype=bool)
    )
    assert torch.equal(lr, torch.zeros_like(lr))


def test_trust_none_survives_the_full_pipeline():
    lr = torch.zeros((1, 2, 2), dtype=torch.float32)
    output = generate_and_summarize(
        lr, generator_from_amplitudes([[0.2, 0.2], [0.2, 0.2]]), 2
    )
    scores = output["sigma_raw"].numpy()
    failures = np.array([[True, False], [False, False]], dtype=bool)

    fitted = fit_empirical_threshold(scores, failures, alpha=0.0)
    assert fitted["threshold"] is None

    trusted = apply_threshold(scores, fitted["threshold"])
    metrics = evaluate_mask(scores, failures, fitted["threshold"])

    assert not trusted.any()
    assert metrics["trusted_pixels"] == 0
    assert metrics["missed_failure_fnr"] == 0.0
    assert metrics["trusted_failure_fraction"] is None


def test_invalid_lr_is_rejected_before_generator_runs():
    lr = torch.zeros((1, 2, 2), dtype=torch.float32)
    lr[0, 0, 0] = float("nan")
    calls = []

    def generator(value, index):
        calls.append(index)
        return value

    with pytest.raises(ValueError, match="NaN or infinity"):
        generate_and_summarize(lr, generator, 2)

    assert calls == []
