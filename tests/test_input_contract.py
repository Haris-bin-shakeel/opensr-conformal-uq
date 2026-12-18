"""Synthetic tests for opt-in declared input contract."""
import pytest
import torch

from input_contract import validate_lr_input
from hr_free_inference import generate_and_summarize


def contract():
    return {
        "declared_bands": ["a", "b"],
        "expected_bands": ["a", "b"],
        "declared_units": "unit",
        "expected_units": "unit",
        "valid_mask": torch.ones((2, 3), dtype=torch.bool),
    }


def test_valid_contract_preserves_input_and_composes_with_inference():
    lr = torch.zeros((2, 2, 3), dtype=torch.float32)
    before = lr.clone()
    assert validate_lr_input(lr, **contract()) is None

    def generator(value, index):
        return value + index * 0.1

    result = generate_and_summarize(lr, generator, 2)
    assert result["passes"].shape == (2, 2, 2, 3)
    assert torch.equal(lr, before)


def test_band_order_and_duplicates_are_rejected():
    lr = torch.zeros((2, 2, 3))
    opts = contract()
    opts["declared_bands"] = ["b", "a"]
    with pytest.raises(ValueError, match="band order"):
        validate_lr_input(lr, **opts)

    opts = contract()
    opts["declared_bands"] = ["a", "a"]
    with pytest.raises(ValueError, match="duplicates"):
        validate_lr_input(lr, **opts)


def test_units_and_explicit_value_range():
    lr = torch.zeros((2, 2, 3))
    opts = contract()
    opts["declared_units"] = "different"
    with pytest.raises(ValueError, match="units"):
        validate_lr_input(lr, **opts)

    validate_lr_input(lr, **contract(), value_range=(0.0, 1.0))
    with pytest.raises(ValueError, match="outside"):
        validate_lr_input(lr, **contract(), value_range=(0.1, 1.0))
    with pytest.raises(ValueError, match="bounds"):
        validate_lr_input(lr, **contract(), value_range=(1.0, 0.0))


def test_mask_requires_all_valid_spatial_boolean_pixels():
    lr = torch.zeros((2, 2, 3))
    opts = contract()
    opts["valid_mask"][0, 0] = False
    with pytest.raises(ValueError, match="masked pixels"):
        validate_lr_input(lr, **opts)

    opts = contract()
    opts["valid_mask"] = torch.ones((2, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="valid_mask"):
        validate_lr_input(lr, **opts)


def test_nonfinite_wrong_dtype_and_band_count_rejected():
    lr = torch.zeros((2, 2, 3))
    lr[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or infinity"):
        validate_lr_input(lr, **contract())

    with pytest.raises(ValueError, match="CPU float32"):
        validate_lr_input(torch.zeros((2, 2, 3), dtype=torch.float64), **contract())

    with pytest.raises(ValueError, match="band count"):
        validate_lr_input(torch.zeros((3, 2, 3)), **contract())
