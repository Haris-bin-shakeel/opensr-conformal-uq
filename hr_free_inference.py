"""HR-independent orchestration for injected SR generators.

This interface does not load an LDSR checkpoint, choose seeds, calibrate
a threshold, or provide a statistical guarantee.
"""
import torch
from hr_free_scores import summarize_passes


def generate_and_summarize(lr, generator, n_runs):
    """Generate SR passes and summarize them without an HR reference.

    lr: finite CPU float32 tensor, shape (channels, height, width).
    generator: callable accepting (lr_copy, pass_index), returning a finite
        CPU float32 tensor of shape (channels, height, width).
    n_runs: integer >= 2.

    Generator/model configuration and random seeds are the caller's
    responsibility. Returns scores and the individual passes in memory.
    """
    if not isinstance(lr, torch.Tensor):
        raise TypeError("lr must be a torch.Tensor")
    if lr.ndim != 3 or any(size < 1 for size in lr.shape):
        raise ValueError("lr must have shape (channels, height, width)")
    if lr.device.type != "cpu" or lr.dtype != torch.float32:
        raise ValueError("lr must be CPU float32")
    if not bool(torch.isfinite(lr).all()):
        raise ValueError("lr contains NaN or infinity")
    if not callable(generator):
        raise TypeError("generator must be callable")
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs < 2:
        raise ValueError("n_runs must be an integer >= 2")

    passes = []
    expected_shape = None

    with torch.no_grad():
        for index in range(n_runs):
            sr = generator(lr.clone(), index)
            if not isinstance(sr, torch.Tensor):
                raise TypeError("generator must return a tensor")
            if sr.ndim != 3 or any(size < 1 for size in sr.shape):
                raise ValueError("generator output must be nonempty 3D")
            if sr.device.type != "cpu" or sr.dtype != torch.float32:
                raise ValueError("generator output must be CPU float32")
            if not bool(torch.isfinite(sr).all()):
                raise ValueError("generator output contains NaN or infinity")
            if expected_shape is None:
                expected_shape = tuple(sr.shape)
            elif tuple(sr.shape) != expected_shape:
                raise ValueError("generator output shapes differ")
            passes.append(sr.detach().clone())

    stack = torch.stack(passes)
    result = summarize_passes(stack)
    result["passes"] = stack
    return result
