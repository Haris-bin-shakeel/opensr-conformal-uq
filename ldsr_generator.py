"""Explicit-seed adapter for an already-loaded LDSR-compatible model.

Caller owns checkpoint/config verification, model evaluation state, band order,
reflectance units, no-data policy and provenance. This module does not read HR.
Torch RNG state is restored around each call; Python/NumPy RNG and concurrency
are not managed. Bitwise reproducibility across hardware is not guaranteed.
"""
import math
import torch


class LDSRGenerator:
    def __init__(self, model, seeds, device="cpu", steps=50,
                 eta=0.95, histogram_matching=True):
        if not callable(getattr(model, "forward", None)):
            raise TypeError("model must provide forward")
        if not isinstance(seeds, (list, tuple)) or len(seeds) < 2:
            raise ValueError("provide at least two explicit seeds")
        if any(isinstance(s, bool) or not isinstance(s, int)
               or s < 0 or s >= 2**63 for s in seeds):
            raise ValueError("seeds must be integers in [0, 2**63)")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if isinstance(eta, bool) or not isinstance(eta, (int, float)):
            raise ValueError("eta must be a finite nonnegative number")
        if not math.isfinite(eta) or eta < 0:
            raise ValueError("eta must be a finite nonnegative number")
        if not isinstance(histogram_matching, bool):
            raise TypeError("histogram_matching must be bool")

        self.model = model
        self.seeds = tuple(seeds)
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("only cpu and cuda devices are supported")
        self.steps = steps
        self.eta = float(eta)
        self.histogram_matching = histogram_matching

    def __call__(self, lr, index):
        if not isinstance(lr, torch.Tensor):
            raise TypeError("LR must be a tensor")
        if (lr.ndim != 3 or lr.shape[0] != 4
                or lr.shape[1] < 1 or lr.shape[2] < 1):
            raise ValueError("LR must have shape (4, height, width)")
        if lr.device.type != "cpu" or lr.dtype != torch.float32:
            raise ValueError("LR must be CPU float32")
        if not bool(torch.isfinite(lr).all()):
            raise ValueError("LR must be finite")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("pass index must be an integer")
        if index < 0 or index >= len(self.seeds):
            raise ValueError("pass index has no configured seed")

        devices = []
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available")
            gpu_index = (
                self.device.index if self.device.index is not None
                else torch.cuda.current_device()
            )
            devices = [gpu_index]

        # Restore CPU RNG and the selected CUDA device RNG after the call.
        # Not suitable for concurrent calls that share global RNG state.
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(self.seeds[index])
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(self.seeds[index])
            with torch.no_grad():
                sr = self.model.forward(
                    lr.unsqueeze(0).to(self.device),
                    sampling_steps=self.steps,
                    sampling_eta=self.eta,
                    histogram_matching=self.histogram_matching,
                )

        expected = (1, 4, lr.shape[1] * 4, lr.shape[2] * 4)
        if not isinstance(sr, torch.Tensor) or tuple(sr.shape) != expected:
            raise ValueError("model output has unexpected shape")
        sr = sr.detach().to(device="cpu")
        if sr.dtype != torch.float32 or not bool(torch.isfinite(sr).all()):
            raise ValueError("model output must be finite float32")
        return sr.squeeze(0)
