# Satellite Super-Resolution Uncertainty: Research Foundation

This repository is an **experimental research foundation** for studying
uncertainty and reference-defined errors in satellite image super-resolution.
It builds on the original LDSR-S2 / SEN2NAIP workflow and adds preliminary
HR-free inference interfaces, regression tests, and CPU test automation.

**Status:** Not a validated deployment system. The empirical pooled-pixel
calibration procedures here do not, by themselves, establish a finite-sample
conformal risk guarantee. Formal guarantees require a theorem-compatible method
and verified assumptions, including the choice of exchangeable units.

Research conducted at the Deep Learning Lab (DLL), TUKL — NUST SEECS, Islamabad.

## What is in the repository?

- `uq2_sampler.py`: original multi-pass LDSR-S2 sampling workflow, including
  sampler arms V, A, and B and saved uncertainty artifacts.
- `uq2_conformal.py`: original reference-defined error, empirical threshold,
  trusted-mask and FNR evaluation.
- `hr_free_scores.py` and `hr_free_inference.py`: preliminary interfaces for
  summarizing multiple SR passes without an HR input.
- `ldsr_generator.py`: a callable adapter for a supplied LDSR-S2 model.
- `input_contract.py`: optional caller-declared input checks; [usage and limitations](docs/INPUT_CONTRACT.md).
- `empirical_mask.py`: an empirical pooled-pixel threshold and mask baseline.
  It is **not** an implementation of conformal risk control.
- `tests/`: regression and synthetic unit tests.
- [Legacy baseline documentation](docs/LEGACY_BASELINE.md): behavior,
  reproduction status and known limitations.

The original evaluation applies a whitening–coloring transform to the mean SR
using the same ROI's HR reference. Its results are therefore **reference-assisted**,
not HR-free inference results. The HR-free components are additive and have not
been validated as a complete deployment system.

## CPU tests

The CPU test workflow is configured in `.github/workflows/cpu-tests.yml`.
It uses the direct dependency versions in `requirements-test.txt`. On a
compatible Linux/Python 3.13 environment, an example test setup is:

~~~bash
python -m pip install \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r requirements-test.txt
python -m pip check
python -m pytest -q -p no:cacheprovider tests
~~~

The GitHub CPU workflow passed on the foundation branch. Direct dependencies
are pinned, but transitive dependencies are not locked. CPU tests do not
validate GPU inference, checkpoint provenance, geospatial inputs, or
scientific generalization. Model inference requires additional dependencies,
a compatible checkpoint and independently verified input preprocessing.

## Historical reference-assisted results

The original README reported the following SEN2NAIP cross-sensor results for
DDIM 50 steps, η = 0.95, 10 passes, α = 0.1, ε = 0.1 and a 25/25
calibration/test split. These values are preserved as historical results;
they are **not a formal risk guarantee**.

| Metric | Raw uncertainty | Patch uncertainty |
| :-- | :-- | :-- |
| Test FNR | 0.0542 | 0.0210 |
| Spearman correlation (uncertainty vs error) | 0.5142 | 0.5879 |
| Trusted mask size | 31.2% | 31.6% |
| Confident failures | 8,896 pixels | 3,450 pixels |

A subsequent user-executed 50-ROI/10-pass Kaggle rerun did not pass the
historical Arm V reference gate: reported test FNR was approximately 0.06798
(raw) and 0.04319 (patch). The reason for the discrepancy is unresolved.
See the legacy documentation and `PROTOCOL.md`; historical protocol and code
differences must not be silently treated as equivalent.

## Interpretation and limitations

- Failure labels use a reference-defined local error threshold. FNR here means
  missed failures divided by all failures; trusted area has a different
  denominator. Neither quantity alone is a guarantee about future scenes.
- The patch score uses smoothed moments and can mix sample variation with
  spatial structure and boundary effects. Related smoothed-moment ideas
  appear in prior work; exact method equivalence is not established here.
- LR/HR channel identity, preprocessing, registration, validity masks and
  cross-sensor reference differences require verification for each dataset.
  A one-ROI exploratory check showed strong sensitivity to reference
  harmonization; it does not establish general performance.
- Geographic independence, model training-data overlap, distribution shifts,
  multi-hardware reproducibility and end-to-end deployment remain open.
- The repository's licensing and the separate terms of datasets, models and
  dependencies require owner review before reuse or redistribution.

## Related work

Adame et al. study conformalized generative super-resolution; Angelopoulos et
al. develop conformal risk control under stated assumptions. Their methods
inform this research but do not automatically certify this implementation.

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
