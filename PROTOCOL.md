# PROTOCOL.md — exact reproduction protocol (conformal UQ on LDSR-S2 / SEN2NAIP)

> **Audit notice — historical protocol:** The text below records the original
> experimental protocol and run notes. It is not an exact, fully pinned
> reproduction specification. Several statements differ from the original
> implementation or remain unverified:
>
> - The sampler resets the ROI index for each calibration/test split; it does
>   not use a single global 0–49 index for both splits.
> - The implementation computes raw uncertainty as the mean over bands of
>   `stack.std(dim=0)` (PyTorch's default correction). Its patch score is
>   `sqrt(clamp(mean_band(box(mean(X**2)) - box(mean(X))**2), min=1e-12))`.
>   These differ from the formulas in section 5 below.
> - The HR array is reordered by `[2,1,0,3]`, but the physical band identity
>   of the inspected demo file has not been independently established.
> - WCT uses the same ROI's HR reference, so the legacy evaluation is
>   reference-assisted. Pooled empirical FNR calibration alone does not
>   establish a finite-sample conformal risk guarantee.
> - The historical Arm V reference gate was not reproduced in the audited
>   reruns. Hardware/TF32 is a hypothesis, not a confirmed cause.
>
> See `docs/LEGACY_BASELINE.md` and the current `README.md`. Historical
> assertions below must be interpreted in light of this notice.


Everything needed to reproduce every number in the README, pinned.
(Values marked [PENDING] are filled when the corresponding run completes.)

## 1. Environment
- Python 3.12.13
- `pip install opensr-model==1.1.1 rioxarray einops scikit-image scipy matplotlib`
- torch/CUDA versions: [PENDING — recorded from the run receipt]

## 2. Data
- HuggingFace dataset `isp-uv-es/SEN2NAIP`, file `cross-sensor/cross-sensor.zip`
- repository revision: 79e93461ad93911ebcd5aa0f342376e4c41e8743
- archive sha256: 4fe9cc4f292320568fea7e39fc86d97fed13ea8cf8f0e37823aa73c4e54019d2
- ROI selection: `sorted()` over ROI folder names → first 50; index 0–24 =
  calibration, 25–49 = test.
- LR: `lr.tif`, float, /10000.0, shape (4,121,121).
  HR: `hr.tif`, /255.0, band reorder `[2,1,0,3]` → RGB-NIR, shape (4,484,484).

## 3. Model
- `opensr-model==1.1.1`, config `config_10m.yaml` (repo main at run date),
  checkpoint `opensr-ldsrs2_v1_0_0.ckpt`
- checkpoint sha256: e2621e3912eb7c14867c3d20c9029607ba941be8e166dc09621860fcac27dc3a
- config denoiser defaults actually in force (temperature etc.):
  [PENDING — dumped verbatim into the run receipt JSON]

## 4. Sampling arms
Common: 10 passes per ROI; seed for pass i on ROI j (0-based j within the 50):
`torch.manual_seed(i + 1000*(j+1))`. Call: `model.forward(lr, sampling_steps=S,
sampling_eta=E)` with `histogram_matching` as listed (v1.1.1 default True).

| Arm | sampling_steps | sampling_eta | histogram_matching | Purpose |
|---|---|---|---|---|
| V | 50 | 0.95 | True (default) | Port validation vs original run |
| A | 1000 | 1.0 | True (default) | Full DDPM-equivalent sampling |
| B | 50 | 0.95 | False | Isolate spectral-correction effect |

Arm V acceptance gate: Spearman(σ_raw) ≈ 0.5142 and CRC FNR ≈ 0.0210 must be
reproduced before Arm A/B results are reported.

## 5. Uncertainty maps (identical across arms)
- From the 10 pass outputs X_1..X_10 (as returned by forward, i.e. including
  the arm's spectral-correction setting):
  - E2 = mean(X²) per pixel/band; E1 = mean(X); var = E2 − E1²
  - σ_raw = sqrt(band-mean var) [per original implementation]
  - σ_patch = sqrt( band-mean( 5×5 box(var) ) ), clamp 1e-12
    (square root AFTER the 5×5 box and band average — order matters)
- Mean SR image: mean over passes → whitening–colouring transform (WCT, SVD
  implementation from the original notebook) matched to HR → `sr_mean_matched`.
  WCT is applied ONLY to the mean image, never to individual passes.

## 6. Scoring + conformal calibration
- D_p = 5×5 box-average of band-mean |sr_mean_matched − hr| (conv2d, padding 2)
- Failure: D_p > ε, ε = 0.10. Target FNR α = 0.10.
- t_α: bisection (60 iters) for the largest t with
  FNR = P(σ ≤ t | D_p > ε) ≤ α on the 25 calibration ROIs (pixels pooled).
- Report on 25 held-out test ROIs: FNR, Spearman(σ, D_p), trusted-mask fraction,
  confident-hallucination pixel count. Per-arm, both σ_raw and σ_patch rows.

### Reference values from the original DDIM-50 run (validated 2026-08-08 against
### the committed notebook's embedded outputs — Arm V must reproduce these)
- Calibration: failure pixels 229,612 / 5,856,400 (3.92%); Cal FNR = 0.1000 both methods.
- σ_raw:   t_α = 0.001908 · Test FNR 0.0542 · mask 31.2% · halluc 8,896 px (0.15%) · Spearman 0.5142
- σ_patch: t_α = 0.003429 · Test FNR 0.0210 · mask 31.6% · halluc 3,450 px (0.06%) · Spearman 0.5879
- Cal mask sizes: 27.3% (raw), 28.1% (patch). Total test pixels 5,856,400 = 25 × 484².

## 7. Run receipts
Each arm writes a JSON receipt: package versions, config dump, checkpoint hash,
per-ROI wall-clock, GPU name, completed pass index (resume support). Receipts
are committed alongside results.

## 8. Run notes (2026-08, three-arm comparison — supersedes [PENDING] markers)
- Env: Python 3.12, pip CUDA torch wheels, opensr-model 1.1.1; GPU: RTX 3090 (TF32 on).
- Arm A amendment: the legacy DDIM path cannot run 1000 steps (CompVis off-by-one, alphacums[1000] OOB). Arm A therefore uses the library's original-steps path: p_sample_ddim(use_original_steps=True, temperature=1.0) over reversed(range(1000)) with the eta=1.0 full-schedule sigmas (exact ancestral DDPM). See uq2_sampler.py forward_ddpm_full().
- Arm V reference gate outcome: rank statistics and sigma aggregates reproduce the June run almost exactly (Spearman within 0.018; cal sigma means identical to 5 decimals; t_alpha within 3%); tail metrics (FNR, hallucination counts) shift with hardware/env (T4 fp32 vs 3090 TF32 — diffusion trajectories diverge). The CRC bound (FNR <= alpha) held in all arms on both hardwares.
- Full per-arm receipts and conformal outputs: results/ directory.
