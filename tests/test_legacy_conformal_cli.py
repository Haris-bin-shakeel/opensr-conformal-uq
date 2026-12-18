
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "uq2_conformal.py"


def write_roi(folder, shift):
    folder.mkdir(parents=True)
    side = 9

    hr = np.zeros((4, side, side), dtype=np.float32)
    sr = np.zeros_like(hr)
    sr[:, 3:6, 3:6] = np.float32(0.9)

    raw = np.linspace(
        0.001, 0.081, side * side, dtype=np.float32
    ).reshape(side, side)
    raw = np.roll(raw, shift, axis=1).copy()
    patch = np.flip(raw, axis=1).copy()

    for name, array in {
        "sr_mean_matched.pt": sr,
        "hr_aligned.pt": hr,
        "sigma_raw.pt": raw,
        "sigma_patch.pt": patch,
    }.items():
        torch.save(torch.from_numpy(array), folder / name)

    return sr, hr, raw, patch


def dp_numpy(sr, hr):
    # Independent numpy implementation of the 5x5 padded error average.
    error = np.abs(sr - hr).mean(axis=0)
    padded = np.pad(error, 2)
    return np.array([
        [padded[y:y+5, x:x+5].sum() / 25.0
         for x in range(error.shape[1])]
        for y in range(error.shape[0])
    ])


def test_original_cli_counts_and_masks(tmp_path):
    arm = tmp_path / "arm_V"
    cal = write_roi(arm / "calibration/cal_0", 0)
    test = write_roi(arm / "test/test_0", 2)

    run = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--arm_dir", str(arm),
            "--epsilon", "0.1",
            "--alpha", "0.1",
        ],
        capture_output=True, text=True, timeout=180
    )

    assert run.returncode == 0, run.stdout + "\n" + run.stderr
    result = json.loads((arm / "conformal_results.json").read_text())

    for split, short, fixture in [
        ("calibration", "cal", cal),
        ("test", "test", test),
    ]:
        sr, hr, raw, patch = fixture
        dp = dp_numpy(sr, hr)

        # Avoid ambiguous float rounding at the failure threshold.
        assert np.min(np.abs(dp - 0.1)) > 1e-6

        fail = dp > 0.1
        assert 0 < int(fail.sum()) < fail.size
        assert result[f"{short}_fail_px"] == int(fail.sum())

        for name, sigma in [("raw", raw), ("patch", patch)]:
            saved = result[name]
            mask = sigma <= saved["t_alpha"]
            missed = int((mask & fail).sum())

            assert abs(
                saved[f"{short}_fnr"] - missed / int(fail.sum())
            ) < 1e-12
            assert abs(
                saved[f"{short}_mask"] - float(mask.mean())
            ) < 1e-12

            if split == "test":
                assert saved["halluc_px"] == missed
            else:
                assert saved["cal_fnr"] <= 0.1

    # Reference gate applies only when explicitly requested.
    assert "PORT_VALIDATION_GATE" not in result


def test_missing_input_fails_without_result(tmp_path):
    arm = tmp_path / "arm_V"
    write_roi(arm / "calibration/cal_0", 0)
    write_roi(arm / "test/test_0", 2)

    (arm / "test/test_0/sigma_patch.pt").unlink()

    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--arm_dir", str(arm)],
        capture_output=True, text=True, timeout=180
    )

    assert run.returncode != 0
    assert not (arm / "conformal_results.json").exists()
