"""Paired inference for the MAE difference between two price regressors."""
import numpy as np


def paired_absolute_error_difference(y_true, prediction_a, prediction_b):
    """d_i = |y_i - b_i| - |y_i - a_i|; positive means B has greater error."""
    arrays = [np.asarray(x, dtype=float) for x in (y_true, prediction_a, prediction_b)]
    if not all(x.ndim == 1 for x in arrays) or len({len(x) for x in arrays}) != 1:
        raise ValueError("Targets and predictions must be aligned 1-D arrays")
    if len(arrays[0]) < 2 or not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("At least two finite observations are required")
    y, a, b = arrays
    return np.abs(y - b) - np.abs(y - a)


def _validate(d, n_resamples, confidence):
    d = np.asarray(d, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("At least two finite paired differences are required")
    if n_resamples < 2 or not 0 < confidence < 1:
        raise ValueError("Invalid resample count or confidence")
    return d


def _summarize(draws, observed, confidence):
    alpha = 1 - confidence
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    # Approximate two-sided test under H0: center bootstrap distribution at 0.
    centered = draws - observed
    p_value = (1 + np.count_nonzero(np.abs(centered) >= abs(observed))) / (len(draws) + 1)
    return {
        "observed": float(observed), "ci_low": float(low), "ci_high": float(high),
        "p_value": float(p_value), "draws": draws,
    }


def paired_bootstrap(d, n_resamples=20_000, confidence=0.95, seed=42, batch_size=256):
    """Resample listings (the paired error differences), not models independently."""
    d = _validate(d, n_resamples, confidence)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples)
    for start in range(0, n_resamples, batch_size):
        size = min(batch_size, n_resamples - start)
        indices = rng.integers(0, len(d), size=(size, len(d)))
        draws[start:start + size] = d[indices].mean(axis=1)
    return _summarize(draws, d.mean(), confidence)


def cluster_bootstrap(d, groups, n_resamples=20_000, confidence=0.95, seed=42,
                      batch_size=256):
    """Resample entire neighbourhoods; preserve within-neighbourhood dependence.

    Use sum(errors) / count(listings), not the unweighted average of district MAEs.
    """
    d = _validate(d, n_resamples, confidence)
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(d):
        raise ValueError("Each paired difference needs a group")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    _, inverse = np.unique(groups.astype(str), return_inverse=True)
    count = np.bincount(inverse)
    sums = np.bincount(inverse, weights=d)
    if len(count) < 2:
        raise ValueError("At least two clusters are required")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples)
    for start in range(0, n_resamples, batch_size):
        size = min(batch_size, n_resamples - start)
        selected = rng.integers(0, len(count), size=(size, len(count)))
        draws[start:start + size] = sums[selected].sum(axis=1) / count[selected].sum(axis=1)
    result = _summarize(draws, d.mean(), confidence)
    result["n_clusters"] = len(count)
    return result
