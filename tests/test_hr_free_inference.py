"""Synthetic tests for the HR-independent orchestration interface."""
import importlib.util
from pathlib import Path

import pytest
import torch

MODULE = Path(__file__).resolve().parents[1] / "hr_free_inference.py"
spec = importlib.util.spec_from_file_location("hr_free_inference", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_generator_uses_lr_and_index_without_hr():
    lr = torch.ones(2, 3, 3)
    seen = []

    def generator(x, index):
        seen.append(index)
        return x + float(index)

    result = module.generate_and_summarize(lr, generator, 3)
    assert seen == [0, 1, 2]
    assert result["passes"].shape == (3, 2, 3, 3)
    assert torch.equal(result["mean_raw"], torch.full_like(lr, 2.0))
    assert torch.allclose(result["sigma_raw"], torch.ones(3, 3))
    assert torch.equal(lr, torch.ones_like(lr))


def test_generator_cannot_mutate_original_lr():
    lr = torch.ones(1, 3, 3)

    def generator(x, index):
        x.add_(index + 1)
        return x

    result = module.generate_and_summarize(lr, generator, 2)
    assert torch.equal(lr, torch.ones_like(lr))
    assert torch.equal(result["passes"][0], torch.full_like(lr, 2.0))
    assert torch.equal(result["passes"][1], torch.full_like(lr, 3.0))


def test_bad_inputs_and_outputs_fail():
    lr = torch.ones(1, 3, 3)
    with pytest.raises(ValueError):
        module.generate_and_summarize(lr, lambda x, i: x, 1)
    with pytest.raises(ValueError):
        module.generate_and_summarize(lr, lambda x, i: x, True)
    with pytest.raises(ValueError):
        module.generate_and_summarize(
            lr, lambda x, i: x if i == 0 else x[:, :2, :], 2
        )
    with pytest.raises(ValueError):
        module.generate_and_summarize(
            lr, lambda x, i: torch.full_like(x, float("nan")), 2
        )
