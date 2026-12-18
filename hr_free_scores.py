"""Reference-free summaries of already-generated SR passes.

This is not an inference pipeline, calibration method, or trust guarantee.
Patch scoring reproduces the legacy formula on CPU float32 inputs.
"""
import torch
import torch.nn.functional as F


def summarize_passes(passes):
    """Return raw mean, raw sigma and legacy-style patch sigma.

    passes: CPU float32 tensor with shape (runs, channels, height, width).
    At least two runs are required for sample standard deviation.
    No HR reference is accepted or accessed.
    """
    if not isinstance(passes, torch.Tensor):
        raise TypeError("passes must be a torch.Tensor")
    if passes.ndim != 4 or passes.shape[0] < 2:
        raise ValueError("expected (runs>=2, channels, height, width)")
    if any(size < 1 for size in passes.shape[1:]):
        raise ValueError("channel and spatial dimensions must be nonempty")
    if passes.device.type != "cpu" or passes.dtype != torch.float32:
        raise ValueError("passes must be CPU float32")
    if not bool(torch.isfinite(passes).all()):
        raise ValueError("passes contain NaN or infinity")

    mean = passes.mean(dim=0)
    raw = passes.std(dim=0, correction=1).mean(dim=0)

    kernel = torch.ones((1, 1, 5, 5), dtype=passes.dtype) / 25.0
    second = F.conv2d(
        (passes ** 2).mean(dim=0).unsqueeze(1),
        kernel, padding=2
    ).squeeze(1)
    local_mean = F.conv2d(
        mean.unsqueeze(1), kernel, padding=2
    ).squeeze(1)
    patch = (second - local_mean ** 2).mean(dim=0)
    patch = torch.sqrt(torch.clamp(patch, min=1e-12))

    return {"mean_raw": mean, "sigma_raw": raw, "sigma_patch": patch}
