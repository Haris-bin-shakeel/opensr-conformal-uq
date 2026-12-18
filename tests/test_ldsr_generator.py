"""CPU mock tests: no real checkpoint, HR reference or GPU is used."""
import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

MODULE = Path(__file__).resolve().parents[1] / "ldsr_generator.py"
spec = importlib.util.spec_from_file_location("ldsr_generator", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeModel:
    def __init__(self):
        self.calls = []

    def forward(self, x, **kwargs):
        self.calls.append(kwargs)
        up = F.interpolate(x, scale_factor=4, mode="nearest")
        return up + torch.rand_like(up)


def test_explicit_settings_shape_and_seed():
    model = FakeModel()
    gen = module.LDSRGenerator(model, [1000, 1001], steps=50,
                               eta=0.95, histogram_matching=True)
    lr = torch.ones(4, 3, 3)
    first = gen(lr, 0)
    again = gen(lr, 0)
    second = gen(lr, 1)
    assert first.shape == (4, 12, 12)
    assert torch.equal(first, again)
    assert not torch.equal(first, second)
    assert model.calls[0] == {
        "sampling_steps": 50,
        "sampling_eta": 0.95,
        "histogram_matching": True,
    }


def test_cpu_rng_is_restored():
    gen = module.LDSRGenerator(FakeModel(), [3, 4])
    lr = torch.ones(4, 3, 3)
    torch.manual_seed(42)
    before = torch.random.get_rng_state().clone()
    gen(lr, 0)
    assert torch.equal(before, torch.random.get_rng_state())


def test_interface_and_invalid_inputs():
    from hr_free_inference import generate_and_summarize
    lr = torch.ones(4, 3, 3)
    gen = module.LDSRGenerator(FakeModel(), [7, 8])
    result = generate_and_summarize(lr, gen, 2)
    assert result["passes"].shape == (2, 4, 12, 12)

    with pytest.raises(ValueError):
        gen(lr, 2)
    with pytest.raises(ValueError):
        gen(torch.ones(3, 3, 3), 0)
    with pytest.raises(ValueError):
        module.LDSRGenerator(FakeModel(), [1, -1])
    with pytest.raises(TypeError):
        module.LDSRGenerator(FakeModel(), [1, 2],
                             histogram_matching="yes")
