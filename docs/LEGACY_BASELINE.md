# Legacy SR uncertainty baseline

Status: working documentation for the original scripts. This file does not
change their behaviour or establish a statistical guarantee.

## Original workflow

`uq2_sampler.py` generates multiple SR passes and saves mean outputs and
raw/patch uncertainty maps. Arms V, A and B remain available.
`uq2_conformal.py` calculates reference-defined Dp, selects an empirical
calibration threshold and evaluates trusted masks.

The saved mean SR used by the original evaluation is matched using the same
ROI's HR reference through WCT. Therefore this evaluation is
**reference-assisted**, not an HR-free deployment pipeline.

## Score and seed behaviour

- Raw uncertainty: sample standard deviation across passes, averaged over bands.
- Patch uncertainty: a zero-padded 5x5 smoothed-moment calculation. It can
  reflect spatial structure and boundaries as well as sample disagreement.
- The sampler enumerates calibration and test splits separately for seeds.
  The protocol describes a global 0–49 ROI index; preserve and document this
  difference until any alternative is explicitly evaluated.
- Similar smoothed-moment scores appear in prior work:
  https://arxiv.org/html/2502.09664v2

## Empirical risk and limitations

The original code defines failure as Dp > epsilon and calculates pooled-pixel
FNR as missed failures divided by all failures. Trusted area uses all pixels
as its denominator. These quantities should not be confused.

Empirical pooled-pixel calibration alone does not establish a finite-sample
conformal risk guarantee. Formal claims require the correct method and
verified assumptions about the loss and exchangeable units.

## Reproduction status

The repository's historical Arm V reference gate failed. A user-reported
50-ROI, 10-pass Kaggle rerun also failed the original reference gate.
Its raw and patch test FNR were approximately 0.06798 and 0.04319.
The source of the reference discrepancy remains unverified.

These are HR-assisted results from one evaluation, not evidence of
independent-scene deployment performance.

## Regression tests

From the repository root, with PyTorch, NumPy, SciPy and pytest installed:

    python -m pytest -v tests

The current tests use synthetic data to check calibration CLI arithmetic,
missing input behaviour, selected sampler score calculations and a structural
seed check. They do not cover full GPU inference, all sampler arms or
statistical guarantees.

## Release principles

1. Preserve original sampler, reference-assisted path and output artifacts.
2. Document code, model, config, data, seeds and environment provenance.
3. Keep any new HR-free path separate and calibrate it separately.
4. Add integration tests and compare strong baselines at matched cost and risk.
5. Evaluate independent scenes and training exposure before generalization claims.
