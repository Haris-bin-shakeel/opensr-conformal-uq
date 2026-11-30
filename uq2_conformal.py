#!/usr/bin/env python3
"""
uq2_conformal.py — Conformal calibration + evaluation on uq2_sampler.py outputs.
Exact clone of conformal_calibration.ipynb mechanics (DEVICE=cpu, EPSILON=0.10,
ALPHA=0.10, KERNEL=5x5, Dp = conv2d(5x5 avg, pad=2) over channel-mean L1
|sr_mean_matched - hr|, bisection 60 iters for largest t with
FNR = P(sigma<=t | dp>eps) <= alpha on pooled calibration pixels).

Arm V REFERENCE GATE (pre-committed tolerances, sealed before first run):
  PASS iff |Spearman_raw - 0.5142| <= 0.02  AND  |Spearman_patch - 0.5879| <= 0.02
       AND |testFNR_raw - 0.0542| <= 0.01   AND  |testFNR_patch - 0.0210| <= 0.01
  (reference values validated 2026-08-08 from the committed notebook outputs;
   tolerance exists only for torch/numpy version drift vs the June Kaggle env)
"""
import argparse, json, os, re, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument("--arm_dir", required=True, help=".../uq2_runs/arm_V (or arm_A / arm_B)")
p.add_argument("--epsilon", type=float, default=0.10)
p.add_argument("--alpha", type=float, default=0.10)
p.add_argument("--ref_check", action="store_true", help="apply Arm-V reference gate")
args = p.parse_args()

EPS, ALPHA = args.epsilon, args.alpha
REF = {"spearman_raw": 0.5142, "spearman_patch": 0.5879,
       "test_fnr_raw": 0.0542, "test_fnr_patch": 0.0210,
       "t_alpha_raw": 0.001908, "t_alpha_patch": 0.003429,
       "mask_raw": 0.312, "mask_patch": 0.316,
       "halluc_raw": 8896, "halluc_patch": 3450}
TOL = {"spearman": 0.02, "fnr": 0.01}

def load_split(split_dir, prefix):
    folders = [d for d in os.listdir(split_dir) if d.startswith(prefix + "_")]
    folders.sort(key=lambda s: int(re.search(r"_(\d+)$", s).group(1)))
    sr, hr, s_raw, s_patch = [], [], [], []
    for f in folders:
        fp = os.path.join(split_dir, f)
        sr.append(torch.load(os.path.join(fp, "sr_mean_matched.pt"), map_location="cpu"))
        hr.append(torch.load(os.path.join(fp, "hr_aligned.pt"), map_location="cpu"))
        s_raw.append(torch.load(os.path.join(fp, "sigma_raw.pt"), map_location="cpu"))
        s_patch.append(torch.load(os.path.join(fp, "sigma_patch.pt"), map_location="cpu"))
    return folders, sr, hr, s_raw, s_patch

def compute_dp(sr, hr):
    """5x5 box average (pad=2) of channel-mean L1 error — notebook-exact."""
    err = (sr - hr).abs().mean(dim=0)                      # (H,W)
    k = torch.ones(1, 1, 5, 5) / 25.0
    return F.conv2d(err[None, None], k, padding=2)[0, 0]   # (H,W)

def pool(split):
    folders, sr, hr, s_raw, s_patch = split
    dps = torch.stack([compute_dp(a, b) for a, b in zip(sr, hr)])   # (N,H,W)
    return (dps.flatten().numpy(),
            torch.stack(s_raw).flatten().numpy(),
            torch.stack(s_patch).flatten().numpy(),
            dps)  # keep per-image dp for later conditional analyses

def fnr_at(t, sigma, fail):
    denom = fail.sum()
    return float((sigma[fail] <= t).sum()) / float(denom) if denom else 0.0

def bisection(sigma, fail, alpha, iters=60):
    lo, hi = float(sigma.min()), float(sigma.max())
    if fnr_at(lo, sigma, fail) > alpha:
        return None  # infeasible even at min sigma
    if fnr_at(hi, sigma, fail) <= alpha:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fnr_at(mid, sigma, fail) <= alpha:
            lo = mid
        else:
            hi = mid
    return lo

t0 = time.time()
cal = load_split(os.path.join(args.arm_dir, "calibration"), "cal")
tst = load_split(os.path.join(args.arm_dir, "test"), "test")
print(f"Loaded {len(cal[0])} cal / {len(tst[0])} test folders")

cal_dp, cal_sraw, cal_spatch, _ = pool(cal)
tst_dp, tst_sraw, tst_spatch, _ = pool(tst)
cal_fail = cal_dp > EPS
tst_fail = tst_dp > EPS
print(f"Cal failure pixels: {int(cal_fail.sum()):,} / {cal_fail.size:,} "
      f"({100*cal_fail.mean():.2f}%)")
print(f"Test failure pixels: {int(tst_fail.sum()):,} / {tst_fail.size:,} "
      f"({100*tst_fail.mean():.2f}%)")

out = {"arm_dir": args.arm_dir, "epsilon": EPS, "alpha": ALPHA,
       "cal_fail_px": int(cal_fail.sum()), "test_fail_px": int(tst_fail.sum()),
       "total_px_per_split": int(cal_fail.size)}

for name, cal_sig, tst_sig in [("raw", cal_sraw, tst_sraw),
                               ("patch", cal_spatch, tst_spatch)]:
    t_alpha = bisection(cal_sig, cal_fail, ALPHA)
    if t_alpha is None:
        print(f"[{name}] INFEASIBLE at alpha={ALPHA}")
        out[f"{name}"] = "infeasible"
        continue
    cal_fnr = fnr_at(t_alpha, cal_sig, cal_fail)
    cal_mask = float((cal_sig <= t_alpha).mean())
    test_fnr = fnr_at(t_alpha, tst_sig, tst_fail)
    test_mask = float((tst_sig <= t_alpha).mean())
    halluc = int(((tst_sig <= t_alpha) & tst_fail).sum())
    rho, _ = spearmanr(tst_sig, tst_dp)
    r = {"t_alpha": t_alpha, "cal_fnr": cal_fnr, "cal_mask": cal_mask,
         "test_fnr": test_fnr, "test_mask": test_mask,
         "halluc_px": halluc, "halluc_rate": halluc / tst_fail.size,
         "spearman": float(rho)}
    out[name] = r
    print(f"\n=== sigma_{name} ===")
    print(f"  t_alpha        = {t_alpha:.6f}")
    print(f"  Cal FNR        = {cal_fnr:.4f} (target <= {ALPHA})")
    print(f"  Cal mask size  = {100*cal_mask:.1f}%")
    print(f"  Test FNR       = {test_fnr:.4f}")
    print(f"  Test mask size = {100*test_mask:.1f}%")
    print(f"  Halluc pixels  = {halluc:,} / {tst_fail.size:,} ({100*halluc/tst_fail.size:.2f}%)")
    print(f"  Spearman r     = {rho:.4f}")

if args.ref_check and isinstance(out.get("raw"), dict) and isinstance(out.get("patch"), dict):
    checks = {
        "spearman_raw":   abs(out["raw"]["spearman"] - REF["spearman_raw"]) <= TOL["spearman"],
        "spearman_patch": abs(out["patch"]["spearman"] - REF["spearman_patch"]) <= TOL["spearman"],
        "test_fnr_raw":   abs(out["raw"]["test_fnr"] - REF["test_fnr_raw"]) <= TOL["fnr"],
        "test_fnr_patch": abs(out["patch"]["test_fnr"] - REF["test_fnr_patch"]) <= TOL["fnr"],
    }
    out["ref_deltas"] = {
        "spearman_raw":   out["raw"]["spearman"] - REF["spearman_raw"],
        "spearman_patch": out["patch"]["spearman"] - REF["spearman_patch"],
        "test_fnr_raw":   out["raw"]["test_fnr"] - REF["test_fnr_raw"],
        "test_fnr_patch": out["patch"]["test_fnr"] - REF["test_fnr_patch"],
        "t_alpha_raw":    out["raw"]["t_alpha"] - REF["t_alpha_raw"],
        "t_alpha_patch":  out["patch"]["t_alpha"] - REF["t_alpha_patch"],
    }
    out["PORT_VALIDATION_GATE"] = "PASS" if all(checks.values()) else "FAIL"
    print("\n=== ARM V PORT-VALIDATION GATE ===")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'} {k} (delta {out['ref_deltas'][k]:+.4f})")
    print(f"  GATE: {out['PORT_VALIDATION_GATE']}")

out["minutes"] = round((time.time() - t0) / 60, 1)
res_path = os.path.join(args.arm_dir, "conformal_results.json")
with open(res_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved {res_path} ({out['minutes']} min)")
