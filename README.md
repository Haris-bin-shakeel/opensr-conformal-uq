# Trustworthy Satellite Super-Resolution via Conformal Risk Control

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)
![Status](https://img.shields.io/badge/Status-Active_Research-orange.svg)

**Bounding confident hallucinations in diffusion-based satellite super-resolution — a NeurIPS 2025 conformal prediction framework adapted to OpenSR on the Sen2NAIP benchmark.**

Research conducted at the **Deep Learning Lab (DLL), TUKL — NUST SEECS**, Islamabad.

## Why this matters

Generative super-resolution models hallucinate. In Earth observation this is a safety problem, not a cosmetic one: a model that confidently draws a building or field that doesn't exist — with *low* variance across stochastic generations — will pass any naive uncertainty check. Standard pixel-wise σ maps give no usable warning. This repo makes that failure measurable and bounded: it applies **Conformal Risk Control** (Angelopoulos et al., NeurIPS 2025, *"Image Super-Resolution with Guarantees via Conformalized Generative Models"*) to OpenSR outputs on Sen2NAIP, producing a distribution-free bound on the false-negative rate of hallucination detection.

## What I found

1. **Deterministic collapse in OpenSR's uncertainty.** Across stochastic forward passes, OpenSR's pixel-wise σ collapses toward near-constant values, so raw variance barely tracks true reconstruction error (Spearman r = 0.51). Uncertainty as shipped is close to uninformative for EO imagery.
2. **Patch-wise conformal calibration fixes the signal.** Replacing raw pixel variance with 5×5 patch reconstruction error + patch variance smoothing raises error correlation (Spearman 0.51 → 0.59) and cuts confident-hallucination pixels by >60% at the same trusted-mask budget.

## Audited results (Sen2NAIP test set, α = 0.1, 25 cal / 25 test images)

| Metric | Baseline (raw σ) | Proposed (patch σ + CRC) |
| :--- | :--- | :--- |
| Test FNR | 0.0542 | **0.0210** |
| Spearman correlation (σ vs error) | 0.5142 | **0.5879** |
| Trusted mask size | 31.2% | **31.6%** |
| Confident hallucinations | 0.15% (8,896 px) | **0.06% (3,450 px)** |

## Current work — trainable multimodal reliability adapter

In progress: a trainable adapter (**SAR guidance via a frozen SSL4EO-S12 Sentinel-1 encoder + ESA WorldCover land-cover priors + cross-attention + edge priors**) on top of a frozen OpenSR diffusion backbone. Early evaluations show consistent improvements over the frozen baseline on PSNR / SSIM / SAM and hallucination rate. Terrain-stratified analysis: gains concentrate on **agricultural and man-made** terrain; **degradation over water and shrubland** — reported as a limitation, not hidden.

## Pipeline

```text
Sentinel-2 LR (10m) ──▶ OpenSR diffusion (5 stochastic passes) ──▶ SR (2.5m)
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
        Patch-wise recon error (Dp)      Patch variance σ (5×5 smoothing)
                    └──────────────┬──────────────┘
                                   ▼
                     Conformal calibration (bisection)
                                   ▼
                        Learned threshold t_α ──▶ Confidence mask
```

## Visualizations

| | |
| --- | --- |
| `hallucinations_patch_test_0.png` | Confident-hallucination mask (red overlay: high confidence σ ≤ t_α, high error Dp > ε) |
| `scatter_comparison.png` | σ-vs-error correlation, raw vs patch-smoothed |
| `sigma_histogram_comparison.png` | Uncertainty dynamic range, raw vs smoothed |

## Repository structure

```text
├── 01_Sen2NAIP_Conformal_Implementation_Part1.ipynb   # framework implementation
├── conformal_calibration.ipynb                        # full calibration + test run
├── conformal_results_updated.txt                      # numerical summary (α, ε, FNR)
├── conformal_final_results.zip                        # experimental artifacts
├── hallucinations_patch_test_0.png                    # hallucination-mask visualization
├── scatter_comparison.png                             # error-correlation analysis
└── sigma_histogram_comparison.png                     # uncertainty distribution
```

## Running

Notebook-driven research repo. `01_...Part1.ipynb` implements the framework; `conformal_calibration.ipynb` reproduces the table above.

```bash
pip install torch numpy matplotlib
# Sen2NAIP ROI patches + OpenSR v1.0.0 checkpoint required (see notebook header cells)
```

## Tech stack

Python · PyTorch · OpenSR v1.0.0 (ESA PhiLab) · SEN2NAIP V1 benchmark · Sentinel-1/2 · NumPy · Matplotlib

## Citation

Conformal framework: *Image Super-Resolution with Guarantees via Conformalized Generative Models* (NeurIPS 2025). OpenSR: ESA PhiLab, v1.0.0. This adaptation: Haris bin Shakeel, DLL Lab, TUKL — NUST SEECS.
