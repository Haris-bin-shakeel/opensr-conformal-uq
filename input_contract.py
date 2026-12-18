"""Optional explicit LR input checks; metadata is caller-declared, not verified.

This validator does not reorder, normalize, clip, resample or fill data.
Masked pixels are rejected; this is not a nodata-handling implementation.
Calling it is optional and does not alter legacy inference behavior.
"""
import math
import numbers

import torch


def _bands(value, name):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a nonempty list or tuple")
    if any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError(f"{name} must contain nonempty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(value)


def validate_lr_input(
    lr, *, declared_bands, expected_bands, declared_units, expected_units,
    valid_mask, value_range=None,
):
    """Validate a caller-supplied contract without changing the LR tensor.

    lr: finite CPU float32 tensor with shape (channels, height, width).
    valid_mask: CPU boolean tensor of shape (height, width); every pixel must
        be valid. No per-band or partial-mask handling is provided.
    value_range: optional explicit inclusive (minimum, maximum); no range is
        assumed when omitted.

    Metadata consistency is checked against caller declarations only; the
    function cannot establish actual sensor identity, units or band order.
    Returns None on success and raises on invalid input.
    """
    if not isinstance(lr, torch.Tensor):
        raise TypeError("lr must be a torch.Tensor")
    if lr.ndim != 3 or any(size < 1 for size in lr.shape):
        raise ValueError("lr must have nonempty (channels, height, width)")
    if lr.device.type != "cpu" or lr.dtype != torch.float32:
        raise ValueError("lr must be CPU float32")
    if not bool(torch.isfinite(lr).all()):
        raise ValueError("lr contains NaN or infinity")

    declared = _bands(declared_bands, "declared_bands")
    expected = _bands(expected_bands, "expected_bands")
    if len(declared) != lr.shape[0] or len(expected) != lr.shape[0]:
        raise ValueError("band count must match tensor channels")
    if declared != expected:
        raise ValueError("declared band order does not match expected order")

    for value in (declared_units, expected_units):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("units must be nonempty strings")
    if declared_units != expected_units:
        raise ValueError("declared units do not match expected units")

    if not isinstance(valid_mask, torch.Tensor):
        raise TypeError("valid_mask must be a torch.Tensor")
    if (valid_mask.device.type != "cpu" or valid_mask.dtype != torch.bool
            or tuple(valid_mask.shape) != tuple(lr.shape[1:])):
        raise ValueError("valid_mask must be CPU bool with spatial shape")
    if not bool(valid_mask.all()):
        raise ValueError("masked pixels are not supported")

    if value_range is not None:
        if not isinstance(value_range, (tuple, list)) or len(value_range) != 2:
            raise ValueError("value_range must contain minimum and maximum")
        low, high = value_range
        if any(isinstance(x, bool) or not isinstance(x, numbers.Real)
               for x in (low, high)):
            raise ValueError("value_range bounds must be real numbers")
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("invalid value_range bounds")
        if bool((lr < low).any()) or bool((lr > high).any()):
            raise ValueError("lr values outside declared range")
