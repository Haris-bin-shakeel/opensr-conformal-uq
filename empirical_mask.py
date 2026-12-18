"""Empirical pooled-pixel mask baseline, not conformal risk control.

Offline fitting requires failure labels computed from reference data.
Applying a frozen threshold requires only scores.

No finite-sample or geographic generalization guarantee is provided.
Unlike legacy bisection, this function explicitly permits trusting no pixels
and rejects calibration data with zero failures.
"""
import numpy as np


def _scores_array(scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("scores must be nonempty and finite")
    return values


def _paired(scores, failures):
    values = _scores_array(scores)
    fail = np.asarray(failures)
    if fail.dtype != np.bool_ or fail.shape != values.shape:
        raise ValueError("failures must be a boolean array matching scores")
    return values, fail


def apply_threshold(scores, threshold):
    """Return trusted pixels, using scores <= threshold.

    threshold=None means trust no pixels. No HR data is required.
    """
    values = _scores_array(scores)
    if threshold is None:
        return np.zeros(values.shape, dtype=bool)
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("threshold must be finite or None")
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite or None")
    return values <= threshold


def evaluate_mask(scores, failures, threshold):
    """Report separate empirical pooled-pixel counts and denominators."""
    values, fail = _paired(scores, failures)
    trusted = apply_threshold(values, threshold)

    total = int(values.size)
    n_fail = int(fail.sum())
    n_trusted = int(trusted.sum())
    missed = int((trusted & fail).sum())

    return {
        "total_pixels": total,
        "failure_pixels": n_fail,
        "trusted_pixels": n_trusted,
        "trusted_failure_pixels": missed,
        "missed_failure_fnr": missed / n_fail if n_fail else None,
        "trusted_area": n_trusted / total,
        "trusted_failure_fraction": missed / n_trusted if n_trusted else None,
    }


def fit_empirical_threshold(scores, failures, alpha):
    """Fit a pooled empirical FNR threshold, not a CRC guarantee.

    The largest observed score satisfying missed_failure_fnr <= alpha is
    selected, accounting for ties. If none is feasible, threshold=None
    means trust nothing. Zero failure labels are rejected as uninformative.
    """
    values, fail = _paired(scores, failures)
    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError("alpha must be between zero and one")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one")

    failure_count = int(fail.sum())
    if failure_count == 0:
        raise ValueError("calibration has zero failures; FNR undefined")

    flat_scores = values.ravel()
    flat_fail = fail.ravel()
    order = np.argsort(flat_scores, kind="stable")
    sorted_scores = flat_scores[order]
    cumulative_fail = np.cumsum(flat_fail[order], dtype=np.int64)

    # Only consider end of each tie group, since acceptance uses <=.
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    feasible = ends[(cumulative_fail[ends] / failure_count) <= alpha]

    threshold = float(sorted_scores[feasible[-1]]) if feasible.size else None
    return {
        "threshold": threshold,
        "alpha": alpha,
        "calibration_metrics": evaluate_mask(values, fail, threshold),
        "method": "empirical_pooled_pixel_fnr",
        "formal_guarantee": False,
    }
