#!/usr/bin/env python3
"""
uq2_sampler.py — Multi-pass stochastic sampling of LDSR-S2 on SEN2NAIP cross-sensor,
exact clone of the original Kaggle Part1 notebook (June run), parameterized into arms.

ARMS:
  V : sampling_steps=50,   eta=0.95, histogram_matching=True   (port validation vs Kaggle)
  A : sampling_steps=1000, eta=1.0,  histogram_matching=True   (full DDPM-equivalent; Simon's ask)
  B : sampling_steps=50,   eta=0.95, histogram_matching=False  (isolate spectral-correction effect)

EXACTNESS CONTRACT (cloned from 01_Sen2NAIP_Conformal_Implementation_Part1.ipynb):
  - global seeds torch/np = 42 at start
  - ROIs = sorted folder names, first 50; cal = [:25], test = [25:]
  - per-split idx RESETS (cal_0..cal_24, test_0..test_24) -> cal/test share seed sets
    (this mirrors the original notebook's process_split(enumerate) behaviour)
  - per pass i: torch.manual_seed(i + 1000*(idx+1)) immediately before forward()
  - LR: rioxarray lr.tif -> float32 tensor .unsqueeze(0)/10000.0, assert (1,4,121,121)
  - HR: hr.tif /255.0, band reorder [2,1,0,3], assert (4,484,484)
  - forward(lr, sampling_steps=S, sampling_eta=E[, histogram_matching=F for arm B only])
    (v1.1.1 default histogram_matching=True — arms V/A do NOT pass it, like the notebook)
  - sigma_patch: mean_sq=mean(stack^2,0); conv5x5(mean_sq); mean_pix=mean(stack,0);
    conv5x5(mean_pix); patch_var = convA - convB^2; mean over C; clamp 1e-12; sqrt
  - sigma_raw: stack.std(dim=0).mean(dim=0)   (torch default unbiased std, as notebook)
  - WCT (SVD whitening-coloring, clamp 0-1) applied ONLY to the mean image
  - saves per ROI: sr_mean_raw.pt, sr_mean_matched.pt, sigma_raw.pt, sigma_patch.pt,
    hr_aligned.pt (float32) + run_manifest.json
DEVIATIONS (documented, deliberate):
  - config_10m.yaml fetched from the v1.1.1 TAG (notebook used 'main', which has since
    moved to v1.2.x with changed defaults); local cache kept for offline reruns
  - resume support: each pass saved to passes/pass_{i}.pt, ROI finalized when all
    N_RUNS passes exist; --keep_passes to retain them (default: delete after finalize)
  - GPU gate: refuses to start if another compute process is on the GPU (--force to override)
  - receipt JSON per arm: env versions, config/ckpt hashes, args, GPU, per-ROI timing
"""
import argparse, hashlib, json, os, subprocess, sys, time
from io import StringIO

import numpy as np
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------- args
p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["V", "A", "B"], required=True)
p.add_argument("--data_root", default=os.path.expanduser(
    "~/Documents/haiderali/Haris_Tukl_Intern/opensr_fair_restart/data/sen2naip_v1_crosssensor/raw_locked"))
p.add_argument("--out_root", default=os.path.expanduser(
    "~/Documents/haiderali/Haris_Tukl_Intern/conformal_prediction/uq2_runs"))
p.add_argument("--n_images", type=int, default=50)
p.add_argument("--n_runs", type=int, default=10)
p.add_argument("--smoke", action="store_true", help="2 ROIs x 2 passes into *_smoke dir")
p.add_argument("--keep_passes", action="store_true")
p.add_argument("--force", action="store_true", help="skip GPU-busy gate")
args = p.parse_args()

ARM = {"V": dict(steps=50,   eta=0.95, hm=True),
       "A": dict(steps=1000, eta=1.0,  hm=True),
       "B": dict(steps=50,   eta=0.95, hm=False)}[args.arm]

N_IMAGES = 2 if args.smoke else args.n_images
N_RUNS   = 2 if args.smoke else args.n_runs
STEPS, ETA, HM = ARM["steps"], ARM["eta"], ARM["hm"]

OUT_DIR  = os.path.join(args.out_root, f"arm_{args.arm}" + ("_smoke" if args.smoke else ""))
CAL_DIR  = os.path.join(OUT_DIR, "calibration")
TEST_DIR = os.path.join(OUT_DIR, "test")
for d in (CAL_DIR, TEST_DIR):
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------------------- GPU gate
def gpu_busy():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        return out
    except Exception:
        return ""
busy = gpu_busy()
if busy and not args.force:
    print(f"ABORT: GPU busy with other compute process(es):\n{busy}\nUse --force to override.")
    sys.exit(1)

# ----------------------------------------------------------------------------- env + seeds (notebook-exact)
torch.manual_seed(42)
np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "GPU not available"

import rioxarray  # noqa: E402  (after gate; heavy import)
from omegaconf import OmegaConf  # noqa: E402
import opensr_model  # noqa: E402
import requests  # noqa: E402

# ----------------------------------------------------------------------------- model (config pinned to v1.1.1 tag)
CONFIG_URL = "https://raw.githubusercontent.com/ESAOpenSR/opensr-model/v1.1.1/opensr_model/configs/config_10m.yaml"
cfg_cache = os.path.join(args.out_root, "config_10m_v1_1_1.yaml")
os.makedirs(args.out_root, exist_ok=True)
if os.path.exists(cfg_cache):
    cfg_text = open(cfg_cache).read()
else:
    cfg_text = requests.get(CONFIG_URL, timeout=60).text
    assert "denoiser" in cfg_text or "first_stage" in cfg_text, "config fetch looks wrong"
    open(cfg_cache, "w").write(cfg_text)
config = OmegaConf.load(StringIO(cfg_text))

print("Loading OpenSR model...")
t0 = time.time()
model = opensr_model.SRLatentDiffusion(config, device=device)
model.load_pretrained("opensr-ldsrs2_v1_0_0.ckpt")
print(f"Model loaded in {time.time()-t0:.0f}s")

# ----------------------------------------------------------------------------- Arm A: native DDPM-1000
# The released DDIM scheduler cannot do 1000 steps (off-by-one: make_ddim_timesteps
# adds +1 -> alphacums[1000] OOB, crash reproduced 2026-08-08). Correct full-length
# ancestral sampling = the library's own original-steps path: p_sample_ddim with
# use_original_steps=True iterates reversed(range(1000)) using
# ddim_sigmas_for_original_num_steps (= exact DDPM posterior sigma at eta=1.0).
# This function is a line-by-line clone of v1.1.1 srmodel.forward() with only the
# sampling loop swapped to that path. temperature=1.0 (config default, receipted).
from opensr_model.diffusion.utils import DDIMSampler
from opensr_model.utils import (assert_tensor_validity, revert_padding,
                                create_no_data_mask, apply_no_data_mask)

@torch.no_grad()
def forward_ddpm_full(model, X, hm=True):
    X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X, padding = assert_tensor_validity(X)
    no_data_mask = create_no_data_mask(X, target_size=X.shape[-1] * 4)
    X = X.clone()
    Xnorm = model._tensor_encode(X)
    ddim = DDIMSampler(model.model)
    # make_schedule only to register buffers; original-steps sigmas depend only on eta
    ddim.make_schedule(ddim_num_steps=500, ddim_eta=1.0, verbose=False)
    # LDM quirk #2: p_sample_ddim(use_original_steps=True) looks for the sigma
    # buffer on the MODEL (self.model.ddim_sigmas_for_original_num_steps) while
    # make_schedule registers it on the SAMPLER. Attach the sampler's computed
    # buffer (eta=1.0 exact DDPM posterior) onto the model once.
    if not hasattr(model.model, "ddim_sigmas_for_original_num_steps"):
        model.model.register_buffer(
            "ddim_sigmas_for_original_num_steps",
            ddim.ddim_sigmas_for_original_num_steps.to(Xnorm.device),
            persistent=False)
    latent = torch.randn(Xnorm.shape, device=Xnorm.device)
    T = ddim.ddpm_num_timesteps  # 1000
    for step in reversed(range(T)):
        latent, _ = ddim.p_sample_ddim(x=latent, c=Xnorm, t=step, index=step,
                                       use_original_steps=True, temperature=1.0)
    sr = model._tensor_decode(latent, spe_cor=hm)
    sr = apply_no_data_mask(sr, no_data_mask)
    sr = revert_padding(sr, padding)
    return sr

def sha256(path, cap=1 << 62):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

ckpt_path = "opensr-ldsrs2_v1_0_0.ckpt" if os.path.exists("opensr-ldsrs2_v1_0_0.ckpt") else None
receipt = {
    "arm": args.arm, "steps": STEPS, "eta": ETA, "histogram_matching_passed_explicitly": (not HM),
    "arm_A_method": ("native DDPM-1000: p_sample_ddim(use_original_steps=True, eta=1.0, "
                     "temperature=1.0) over reversed(range(1000)); DDIM 1000-step path "
                     "has off-by-one (alphacums[1000] OOB) — crash receipted 2026-08-08")
                    if args.arm == "A" else "n/a",
    "n_images": N_IMAGES, "n_runs": N_RUNS, "smoke": args.smoke,
    "python": sys.version, "torch": torch.__version__,
    "opensr_model": getattr(opensr_model, "__version__", "unknown(pip==1.1.1)"),
    "numpy": np.__version__, "device": torch.cuda.get_device_name(0),
    "config_url": CONFIG_URL, "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
    "ckpt_sha256": sha256(ckpt_path) if ckpt_path else "ckpt not in cwd (downloaded by package)",
    "config_denoiser_settings": OmegaConf.to_container(config.denoiser_settings)
        if "denoiser_settings" in config else "n/a",
    "data_root": args.data_root, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "rois": [],
}

# ----------------------------------------------------------------------------- data (notebook-exact selection)
all_rois = sorted([d for d in os.listdir(args.data_root) if d.startswith("ROI_")])
sel = [os.path.join(args.data_root, r) for r in all_rois[:N_IMAGES]]
cal_rois, test_rois = sel[: N_IMAGES // 2], sel[N_IMAGES // 2:]
print(f"{len(sel)} ROIs: {len(cal_rois)} cal / {len(test_rois)} test")

# ----------------------------------------------------------------------------- WCT (verbatim clone)
def match_color_wct(input_image_np, target_image_np, device):
    input_t = torch.tensor(input_image_np, dtype=torch.float32).unsqueeze(0).to(device)
    target_t = torch.tensor(target_image_np, dtype=torch.float32).unsqueeze(0).to(device)
    input_img = input_t.permute(0, 2, 3, 1)
    target = target_t.permute(0, 2, 3, 1)
    batch_size, height, width, nc = target.shape
    sh = input_img.shape
    input_img = input_img.view(batch_size, -1, nc)
    target = target.view(batch_size, -1, nc)
    mu_c = input_img.mean(1, keepdim=True)
    mu_s = target.mean(1, keepdim=True)
    cov_c = torch.matmul((input_img - mu_c).transpose(2, 1), input_img - mu_c) / float(input_img.size(1))
    cov_s = torch.matmul((target - mu_s).transpose(2, 1), target - mu_s) / float(target.size(1))
    u_c, sig_c, _ = torch.linalg.svd(cov_c)
    u_s, sig_s, _ = torch.linalg.svd(cov_s)
    u_c_i = u_c.transpose(2, 1)
    u_s_i = u_s.transpose(2, 1)
    scl_c = torch.diag_embed(1.0 / torch.sqrt(torch.clamp(sig_c, 1e-8, 1e8)))
    scl_s = torch.diag_embed(torch.sqrt(torch.clamp(sig_s, 1e-8, 1e8)))
    tmp_mat = u_s @ scl_s @ u_s_i @ u_c @ scl_c @ u_c_i
    tmp_vec = mu_s - mu_c @ tmp_mat.transpose(2, 1)
    matched = input_img @ tmp_mat.transpose(2, 1) + tmp_vec
    matched = matched.contiguous().clamp_(0.0, 1.0).view(sh)
    return matched.permute(0, 3, 1, 2).squeeze(0).cpu().numpy()

# ----------------------------------------------------------------------------- main loop (notebook-exact)
FINAL_FILES = ["sr_mean_raw.pt", "sr_mean_matched.pt", "sigma_raw.pt", "sigma_patch.pt", "hr_aligned.pt"]
manifest = []

def process_split(roi_list, save_dir, prefix):
    for idx, roi_path in enumerate(roi_list):          # idx resets per split — notebook behaviour
        roi_name = os.path.basename(roi_path)
        out_folder = os.path.join(save_dir, f"{prefix}_{idx}")
        os.makedirs(out_folder, exist_ok=True)

        if all(os.path.exists(os.path.join(out_folder, f)) for f in FINAL_FILES):
            print(f"[{prefix} {idx}] already finalized — skip")
            continue
        print(f"\n[{prefix.upper()} {idx+1:02d}/{len(roi_list)}] {roi_name}", flush=True)
        t_img = time.time()

        lr_xr = rioxarray.open_rasterio(os.path.join(roi_path, "lr.tif"))
        lr_tensor = (torch.tensor(lr_xr.values, dtype=torch.float32).unsqueeze(0) / 10000.0).to(device)
        hr_np = rioxarray.open_rasterio(os.path.join(roi_path, "hr.tif")).values / 255.0
        hr_np = hr_np[[2, 1, 0, 3], :, :]
        hr_tensor = torch.tensor(hr_np, dtype=torch.float32)
        assert lr_tensor.shape == (1, 4, 121, 121)
        assert hr_tensor.shape == (4, 484, 484)

        pass_dir = os.path.join(out_folder, "passes")
        os.makedirs(pass_dir, exist_ok=True)
        stack = []
        for i in range(N_RUNS):
            pf = os.path.join(pass_dir, f"pass_{i}.pt")
            if os.path.exists(pf):
                stack.append(torch.load(pf, map_location="cpu")); continue
            torch.manual_seed(i + 1000 * (idx + 1))
            if args.arm == "A":  # native DDPM-1000 (library original-steps path)
                sr_out = forward_ddpm_full(model, lr_tensor, hm=True)
            elif HM:   # notebook-exact call (does not pass histogram_matching)
                sr_out = model.forward(lr_tensor, sampling_steps=STEPS, sampling_eta=ETA)
            else:    # arm B only
                sr_out = model.forward(lr_tensor, sampling_steps=STEPS, sampling_eta=ETA,
                                       histogram_matching=False)
            t = sr_out.detach().cpu().squeeze()
            torch.save(t, pf)
            stack.append(t)
            print(f"  pass {i+1}/{N_RUNS} done ({time.time()-t_img:.0f}s elapsed)", flush=True)

        stack_t = torch.stack(stack, dim=0)

        # EXACT NEURIPS PATCH VARIANCE (clone)
        mean_sq = torch.mean(stack_t ** 2, dim=0)
        avg_pool = (torch.ones(1, 1, 5, 5) / 25.0).to(device)
        convolved_second_moment = F.conv2d(mean_sq.unsqueeze(1).to(device), avg_pool, padding=2).squeeze(1).cpu()
        mean_pixels = torch.mean(stack_t, dim=0)
        convolved_mean = F.conv2d(mean_pixels.unsqueeze(1).to(device), avg_pool, padding=2).squeeze(1).cpu()
        patch_var = convolved_second_moment - (convolved_mean ** 2)
        patch_var_mean = torch.clamp(patch_var.mean(dim=0), min=1e-12)
        sigma_patch_np = torch.sqrt(patch_var_mean).numpy()
        sigma_raw_np = stack_t.std(dim=0).mean(dim=0).numpy()
        sr_mean_raw_np = mean_pixels.numpy()
        sr_mean_matched_np = match_color_wct(sr_mean_raw_np, hr_np, device)

        for a in (sigma_raw_np, sigma_patch_np, sr_mean_raw_np, sr_mean_matched_np):
            assert not np.isnan(a).any()

        torch.save(torch.tensor(sr_mean_raw_np, dtype=torch.float32), os.path.join(out_folder, "sr_mean_raw.pt"))
        torch.save(torch.tensor(sr_mean_matched_np, dtype=torch.float32), os.path.join(out_folder, "sr_mean_matched.pt"))
        torch.save(torch.tensor(sigma_raw_np, dtype=torch.float32), os.path.join(out_folder, "sigma_raw.pt"))
        torch.save(torch.tensor(sigma_patch_np, dtype=torch.float32), os.path.join(out_folder, "sigma_patch.pt"))
        torch.save(torch.tensor(hr_np, dtype=torch.float32), os.path.join(out_folder, "hr_aligned.pt"))

        if not args.keep_passes:
            for i in range(N_RUNS):
                pf = os.path.join(pass_dir, f"pass_{i}.pt")
                if os.path.exists(pf):
                    os.remove(pf)
            try: os.rmdir(pass_dir)
            except OSError: pass

        dt = time.time() - t_img
        print(f"  Done in {dt:.0f}s | sigma_raw_mean={sigma_raw_np.mean():.5f} | "
              f"sigma_patch_mean={sigma_patch_np.mean():.5f}", flush=True)
        rec = {"split": prefix, "index": idx, "roi": roi_name, "seconds": round(dt, 1),
               "sigma_raw_mean": float(sigma_raw_np.mean()),
               "sigma_patch_mean": float(sigma_patch_np.mean())}
        manifest.append(rec); receipt["rois"].append(rec)
        with open(os.path.join(OUT_DIR, "receipt.json"), "w") as f:
            json.dump(receipt, f, indent=2)

process_split(cal_rois, CAL_DIR, "cal")
process_split(test_rois, TEST_DIR, "test")

with open(os.path.join(OUT_DIR, "run_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
receipt["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
with open(os.path.join(OUT_DIR, "receipt.json"), "w") as f:
    json.dump(receipt, f, indent=2)
print(f"\n=== ARM {args.arm} COMPLETE === out: {OUT_DIR}")
