"""Synthetic CPU checks; no reference image or model is used."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

MODULE = Path(__file__).resolve().parents[1] / "hr_free_scores.py"
spec = importlib.util.spec_from_file_location("hr_free_scores", MODULE)
scores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scores)


def test_scores_against_independent_numpy():
    rng = np.random.default_rng(71)
    x = rng.random((3, 2, 7, 8), dtype=np.float32)
    out = scores.summarize_passes(torch.from_numpy(x))

    mean = x.mean(axis=0)
    raw = x.std(axis=0, ddof=1).mean(axis=0)

    # Independent zero-padded 5x5 arithmetic.
    second = (x ** 2).mean(axis=0)
    a = np.pad(second, ((0, 0), (2, 2), (2, 2)))
    b = np.pad(mean, ((0, 0), (2, 2), (2, 2)))
    patch = np.empty((7, 8), dtype=np.float32)
    for row in range(7):
        for col in range(8):
            e2 = a[:, row:row+5, col:col+5].mean(axis=(1, 2))
            e1 = b[:, row:row+5, col:col+5].mean(axis=(1, 2))
            patch[row, col] = np.sqrt(max(float((e2 - e1**2).mean()), 1e-12))

    np.testing.assert_allclose(out["mean_raw"].numpy(), mean, atol=1e-6)
    np.testing.assert_allclose(out["sigma_raw"].numpy(), raw, atol=1e-6)
    np.testing.assert_allclose(out["sigma_patch"].numpy(), patch, atol=1e-6)


def test_identical_passes_do_not_imply_zero_patch_score():
    x = torch.arange(81, dtype=torch.float32).reshape(1, 1, 9, 9) / 80
    out = scores.summarize_passes(x.repeat(2, 1, 1, 1))
    assert torch.count_nonzero(out["sigma_raw"]) == 0
    assert out["sigma_patch"][4, 4] > 0


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        scores.summarize_passes(torch.zeros(1, 2, 3, 3))
    with pytest.raises(ValueError):
        scores.summarize_passes(torch.full((2, 1, 3, 3), float("nan")))
    with pytest.raises(ValueError):
        scores.summarize_passes(torch.zeros(2, 1, 3, 3, dtype=torch.float64))
