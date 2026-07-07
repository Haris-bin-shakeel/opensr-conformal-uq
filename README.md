# Trustworthy Satellite Super-Resolution via Conformal Risk Control

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Research](https://img.shields.io/badge/Status-Research_Prototype-orange.svg)

## Abstract
This repository presents an experimental integration of two independent research frameworks into a unified uncertainty-aware remote sensing super-resolution pipeline. I combine the generative capabilities of **OpenSR** (Latent Diffusion for Sentinel-2) with the statistical guarantees of **Conformal Risk Control (CRC)** introduced at NeurIPS 2025 (*"Image Super-Resolution with Guarantees via Conformalized Generative Models"*). Evaluated on the Sen2NAIP benchmark, this work introduces a patch-adapted conformal calibration method that mathematically bounds the False Negative Rate (FNR) of hallucinations in satellite super-resolution, isolating regions where the model is confidently incorrect.

## Motivation
Generative diffusion models have demonstrated significant efficacy in Image Super-Resolution (SR). However, when deployed in Earth Observation (EO) scenarios—such as urban planning, climate monitoring, and agricultural surveillance—these models introduce a critical safety risk: **Confident Hallucinations**. In instances where a model consistently hallucinates a non-existent structure (e.g., placing vegetation where a building exists) with low variance across stochastic generations, standard point estimates fail to warn the end-user. Ensuring the trustworthiness of generated satellite imagery requires rigorous, distribution-free statistical bounds on these failures.

## Problem Statement
The central problem addressed in this repository is the detection and quantification of confident hallucinations in multi-spectral super-resolution. Specifically:
1. **OpenSR** provides raw pixel-wise uncertainty maps ($\sigma$) derived from multiple stochastic forward passes, but lacks formal statistical guarantees regarding the acceptable threshold for safe usage.
2. **Conformal Risk Control** provides mathematical bounds on the hallucination rate, but was empirically designed and evaluated exclusively on Natural Images, which do not suffer from the severe sub-pixel edge jitter and radiometric distortions inherent to satellite imagery.

## Research Background
This pipeline integrates two foundational methodologies:
- **OpenSR (ESA-Funded):** A cross-sensor latent diffusion model that super-resolves Sentinel-2 imagery (10m) to approximate high-resolution targets, natively outputting a raw variance map.
- **Conformalized Generative Models (NeurIPS 2025):** A framework that calibrates generative uncertainty against a reconstruction error metric ($D_p$) using a bisection search to guarantee the expected FNR remains below a user-defined threshold $\alpha$.

## Methodology
To adapt the natural-image conformal framework to the remote sensing domain, I implement a modified pipeline focused on spatial consistency. Satellite imagery is highly susceptible to 1-pixel translational shifts, which artificially inflates raw pixel-level variance.

To counteract this, I replace raw pixel variance with **Patch-wise Reconstruction Error and Patch Variance Smoothing**. By applying a $5 \times 5$ averaging kernel, the conformal calibration is conditioned on neighborhood structural integrity rather than isolated pixel jitter. The learned threshold ($t_\alpha$) is then used to generate a binary Confidence Mask, strictly separating trusted SR regions from potential hallucinations.

## Pipeline Diagram
```text
[ Sentinel-2 Low Resolution (10m) ]
                │
                ▼
      [ OpenSR Diffusion ] ───── (5 Stochastic Forward Passes)
                │
                ▼
  [ Super Resolved Images (2.5m) ]
                │
                ├─────────────────────────────────────────┐
                ▼                                         ▼
[ Patch-wise Reconstruction Error (Dp) ]      [ Patch Variance Map (σ) ]
 (Measured against NAIP Ground Truth)          (Smoothed via 5x5 Kernel)
                │                                         │
                └───────────────────┬─────────────────────┘
                                    ▼
                        [ Conformal Calibration ]
                  (Bisection Search on Calibration Set)
                                    │
                                    ▼
                      [ Learned Threshold (t_α) ]
                                    │
                                    ▼
                         [ Confidence Mask ]
                  (Isolating Confident Hallucinations)
```

## Repository Structure
```text
├── conformal_final_results.zip         # Compressed archive of experimental results
├── conformal_results_updated.txt       # Numerical summary of calibration and FNR bounds
├── cross-sensor/                       # Dataset directory (Sen2NAIP ROI patches)
├── hallucinations_patch_test_24.png    # Visualization of confident hallucination masks
├── scatter_comparison.png              # Scatter plot of Dp vs. Sigma (Raw vs. Patch)
├── sigma_histogram_comparison.png      # Density distribution of uncalibrated vs. smoothed Sigma
├── run_manifest.json                   # Job configuration and execution logs
└── README.md                           # Project documentation
```

## Experimental Workflow
1. **Dataset Split:** The Sen2NAIP dataset is partitioned into a Calibration set and a Test set.
2. **Error Calculation:** Fidelity error ($D_p$) is computed as the $L_1$ norm between the OpenSR prediction and the NAIP ground truth, smoothed over a $5 \times 5$ window.
3. **Threshold Calibration:** A bisection search minimizes the FNR on the calibration set to find the maximum allowable uncertainty threshold ($t_\alpha$) such that $\text{FNR} \le 10\%$.
4. **Test Set Evaluation:** The learned $t_\alpha$ is strictly applied to the unseen test set to evaluate hallucination isolation and dynamic range improvements.

## Results
I compared the baseline approach (OpenSR Raw Pixel STD) against my adapted approach (NeurIPS-inspired Patch Variance). The empirical evaluation on the Sen2NAIP test set demonstrates significant improvements in error correlation and hallucination suppression.

| Metric | Baseline (Raw Sigma) | Proposed (Patch Sigma) |
| :--- | :--- | :--- |
| **Calibration Target $\alpha$** | 0.1000 | 0.1000 |
| **Test FNR** | 0.0542 | **0.0210** |
| **Spearman Correlation ($r$)** | 0.5142 | **0.5879** |
| **Test Mask Size (Trusted)** | 31.2% | **31.6%** |
| **Confident Hallucination Rate**| 0.15% (8,896 pixels) | **0.06% (3,450 pixels)** |

## Visualizations

### 1. Hallucination Detection on Unseen Data
*The red overlay indicates pixels where the model is highly confident ($\sigma \le t_\alpha$) but fundamentally incorrect ($D_p > \epsilon$).*
![Hallucination Mask](hallucinations_patch_test_0.png)

### 2. Error Correlation Analysis
*Demonstrating the improved positive correlation between the Patch Variance signal and actual physical reconstruction error.*
![Scatter Comparison](scatter_comparison.png)

### 3. Uncertainty Density Distribution
*Histogram comparing the dynamic range and separation capabilities of Raw vs. Patch-smoothed uncertainty.*
![Histogram Comparison](sigma_histogram_comparison.png)

## Key Findings
1. **Raw Variance is Insufficient for Satellite SR:** Directly utilizing the raw standard deviation of multiple diffusion passes yields a weak correlation with actual errors due to satellite-specific noise parameters.
2. **Patch Smoothing Improves Separation:** Implementing a $5 \times 5$ patch-wise variance metric increases the dynamic range of the uncertainty signal, allowing for a cleaner separation between inherently confident pixels and uncertain edges.
3. **Empirical Robustness:** The adapted Patch-Sigma pipeline successfully reduced the confident hallucination rate by over 60% (from 8,896 to 3,450 pixels) while maintaining a consistent trusted mask size of ~31.6% on unseen data.

## Research Contribution
This work provides an empirical proof-of-concept that the Conformal Risk Control framework (designed for natural images) can be successfully adapted to multi-spectral remote sensing. By replacing point-wise variance with a spatially aware patch-variance algorithm, this pipeline bridges the gap between uncalibrated generative predictions and statistically guaranteed trustworthiness in Earth Observation models.

## Current Limitations
- **Computational Overhead:** Executing 5 to 10 stochastic forward passes through a Latent Diffusion Model per S2 image tile introduces significant inference latency, making real-time deployment challenging.
- **Threshold Sensitivity:** The performance of the confidence mask is highly dependent on the choice of the error threshold ($\epsilon$) and target FNR ($\alpha$), which must be manually tuned based on the specific end-user tolerance for risk.
- **Spatial Focus:** The current $D_p$ metric primarily captures structural and spatial anomalies. Purely spectral hallucinations (e.g., correct structure but incorrect NIR reflectance) may require a modified multidimensional fidelity metric.

## Future Work
- **Single-Step Uncertainty:** Investigating the integration of conformal calibration directly into single-step diffusion models (e.g., Consistency Models) to eliminate the need for costly multi-pass sampling.
- **Multi-Modal Validation:** Expanding the conformal calibration pipeline to include SAR (Sentinel-1) modalities, evaluating if radar backscatter variance behaves similarly to optical variance under conformal bounds.
- **Task-Aware Calibration:** Tailoring the $D_p$ error metric to specific downstream tasks, such as semantic segmentation (e.g., mapping building footprints) rather than pure $L_1$ pixel reconstruction.

## References
1. **OpenSR:** Trustworthy Super-Resolution of Multispectral Sentinel-2 Imagery with Latent Diffusion. *Donike et al.* (European Space Agency, Φ-lab). [[Link]](https://opensr.eu)
2. **NeurIPS 2025:** Image Super-Resolution with Guarantees via Conformalized Generative Models. *Adame et al.* [[Link]](https://arxiv.org/abs/2405.15049)
3. **Sen2NAIP Benchmark:** A cross-sensor dataset for optical satellite image super-resolution. [[Link]](https://huggingface.co/datasets/isp-uv-es/SEN2NAIP)

## Citation
If you find this experimental integration useful for your research, please consider citing:
```bibtex
@misc{opensr_conformal_2026,
  author = {Haris, Muhammad},
  title = {Trustworthy Satellite Super-Resolution via Conformal Risk Control},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Haris-bin-shakeel/opensr-conformal-uq}}
}
```

## License
This project is licensed under the MIT License - see the `LICENSE` file for details.

## Acknowledgements
I acknowledge the authors of the **OpenSR** framework and the **NeurIPS Conformalized Generative Models** paper for open-sourcing their foundational research. Dataset infrastructure provided by HuggingFace and ESA.
