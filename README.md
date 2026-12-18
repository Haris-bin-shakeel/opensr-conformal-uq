# Conformal Risk Control for Diffusion-Based Satellite Super-Resolution

> **Current research status:** This repository is an experimental foundation,
> not a validated deployment system. The historical description below includes
> claims about conformal risk control and distribution-free FNR guarantees;
> those claims have not been established for the current pooled-pixel
> calibration implementation. Empirical calibration results alone are not a
> finite-sample guarantee. Formal claims require a theorem-compatible procedure
> and verified assumptions, including the choice of exchangeable units.
>
> The original evaluation uses the HR reference for WCT matching and is
> therefore reference-assisted. The additive HR-free inference components and
> empirical masking baseline are preliminary; the latter is not CRC.
> The historical Arm V reference gate has not been reproduced successfully.
> See [legacy baseline documentation](docs/LEGACY_BASELINE.md) for details.


**Bounding confident hallucinations in diffusion-based satellite super-resolution:
the patch-variance uncertainty construction of Adame, Csillag & Goedert
(NeurIPS 2025), calibrated with conformal risk control (Angelopoulos et al.)
for false-negative-rate guarantees, applied to the LDSR-S2 latent-diffusion
model on the SEN2NAIP cross-sensor benchmark.**

Research conducted at the Deep Learning Lab (DLL), TUKL — NUST SEECS, Islamabad.

> **Status (active research):** a two-sampler comparison (DDIM-50 vs full
> 1000-step DDPM sampling) is currently running to test whether the variance
> collapse reported below is a sampler artifact. Results, with a fully pinned
> reproduction protocol, will be added here. See `PROTOCOL.md`.

## Why this matters

Generative super-resolution models hallucinate. In Earth observation this is a
safety problem, not a cosmetic one: a model that confidently draws a building or
field that does not exist — with *low* variance across stochastic generations —
will pass any naive uncertainty check. This repository makes that failure mode
measurable and bounded: it applies Conformal Risk Control to LDSR-S2 outputs on
SEN2NAIP, producing a distribution-free bound on the false-negative rate of
hallucination detection.

## What was found (DDIM, 50 steps, η = 0.95 — see Protocol)

1. **Near-constant pixel-wise σ.** Across 10 stochastic passes, the pixel-wise σ
   of LDSR-S2 collapses toward a narrow range, so raw variance only weakly tracks
   true reconstruction error (Spearman r = 0.5142). Whether this is a property of
   the model, of the fast DDIM sampling settings, or of the per-pass spectral
   correction (the package default `histogram_matching=True` re-maps every pass
   onto the LR histograms) is **exactly what the ongoing two-sampler comparison
   is designed to separate** — no causal claim is made here yet.
2. **Patch-wise conformal calibration restores a usable signal.** Replacing raw
   pixel variance with 5×5 patch statistics + conformal risk control raises
   error correlation (Spearman 0.5142 → 0.5879) and reduces confident-hallucination
   pixels by >60 % at an equal trusted-mask budget.

## Audited results (SEN2NAIP cross-sensor, α = 0.1, ε = 0.1, 25 cal / 25 test ROIs)

Sampler: DDIM, 50 steps, η = 0.95, package-default spectral correction
(`histogram_matching=True`); per-pass seeds `i + 1000·(roi_idx+1)`; the
whitening–colouring transform is applied **only to the mean SR image** before
Dp scoring — both σ maps are computed from the (spectrally corrected) pass
outputs directly.

| Metric | Baseline (raw σ) | Proposed (patch σ + CRC) |
| :-- | :-- | :-- |
| Test FNR | 0.0542 | **0.0210** |
| Spearman correlation (σ vs error) | 0.5142 | **0.5879** |
| Trusted mask size | 31.2 % | **31.6 %** |
| Confident hallucinations | 0.15 % (8,896 px) | **0.06 % (3,450 px)** |

## Method provenance (stated precisely)

- **σ construction follows Adame et al. exactly:** patch variance via the
  second-moment decomposition `E[X²∗K] − (E[X∗K])²` with a 5×5 box kernel K —
  their proposed way of smoothing uncertainty without undoing the
  super-resolution.
- **The calibrated guarantee differs by design:** Adame et al.'s Eq. (1)
  controls the expected *supremum* fidelity error over the trusted mask;
  this repository instead controls the pixel-pooled **false-negative rate**
  P(σ ≤ t | D_p > ε) ≤ α via conformal risk control (Angelopoulos et al.,
  2022) — the classic FNR instantiation of CRC. Both are valid conformal
  guarantees; they are different theorems.
- **Known deviations from Adame et al.:** comparisons in 4-band reflectance
  space rather than Lab (Lab is undefined for NIR); D_p computed as the 5×5
  box average of the band-mean absolute error (a conservative variant of
  their neighborhood-averaged metric — |diff|∗K ≥ |diff∗K|); no additional
  Gaussian blur after the patch-variance map.

## Protocol (summary — full details in `PROTOCOL.md`)

- **Dataset:** SEN2NAIP (Aybar et al., *Scientific Data*, 2024,
  doi:10.1038/s41597-024-04214-y), `cross-sensor` split, the first 50 ROI folders
  in sorted order: ROIs 1–25 = calibration, 26–50 = test. `lr.tif` (10 m, /10000)
  and `hr.tif` (2.5 m, /255, band order remapped to RGB-NIR) as distributed.
- **Model:** LDSR-S2 (`opensr-model` v1.1.1, checkpoint `opensr-ldsrs2_v1_0_0.ckpt`)
  — Donike et al., IEEE JSTARS 2025, doi:10.1109/JSTARS.2025.3542220, developed
  within the ESA OpenSR project.
- **Uncertainty:** 10 stochastic passes per ROI; σ_patch = sqrt(band-mean of
  5×5-box patch variance), variance formed as E[X²] − E[X]² over passes,
  clamped at 1e-12.
- **Conformal calibration:** D_p = 5×5 box-averaged band-mean L1 error;
  bisection for the largest t_α with FNR ≤ α on the calibration split
  (conformal risk control).

## Current work — multimodal reliability adapter (design stage)

A trainable adapter (SAR guidance via a frozen SSL4EO-S12 Sentinel-1 encoder,
land-cover priors, cross-attention) on top of a frozen diffusion backbone is in
the design/feasibility stage. No evaluated results are claimed here yet; this
section will be updated when audited numbers exist.

## Limitations (stated up front)

- 50 ROIs, single checkpoint, single scene domain (US NAIP coverage).
- All reported numbers so far are from one sampler setting (DDIM-50/η 0.95);
  the sampler- and spectral-correction-dependence is under active measurement.
- Per-pass spectral correction (package default) may compress inter-pass
  variance; quantifying this is part of the ongoing comparison.

## Citations

- **Conformal SR method:** Adame, Csillag & Goedert, *Image Super-Resolution with
  Guarantees via Conformalized Generative Models*, NeurIPS 2025, arXiv:2502.09664.
- **Conformal risk control (foundation):** Angelopoulos, Bates, Fisch, Lei &
  Schuster, *Conformal Risk Control*, arXiv:2208.02814.
- **Model:** Donike, Aybar, Gómez-Chova & Kalaitzis, *Trustworthy Super-Resolution
  of Multispectral Sentinel-2 Imagery with Latent Diffusion*, IEEE JSTARS 2025,
  doi:10.1109/JSTARS.2025.3542220.
- **Dataset:** Aybar et al., *SEN2NAIP: A large-scale dataset for Sentinel-2 Image
  Super-Resolution*, Scientific Data 11, 1389 (2024), doi:10.1038/s41597-024-04214-y.

This adaptation: Haris bin Shakeel, DLL Lab, TUKL — NUST SEECS.
