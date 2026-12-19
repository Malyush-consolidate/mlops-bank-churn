import numpy as np
import pytest

from src.statistical_comparison import (
    paired_absolute_error_difference, paired_bootstrap, cluster_bootstrap,
)


def test_paired_difference_agrees_with_mae():
    y = np.array([10, 20, 30, 40])
    a = np.array([9, 20, 25, 50])
    b = np.array([10, 22, 23, 45])
    d = paired_absolute_error_difference(y, a, b)
    np.testing.assert_array_equal(d, [-1, 2, 2, -5])
    assert np.isclose(d.mean(), np.abs(y-b).mean() - np.abs(y-a).mean())


def test_bootstrap_is_reproducible():
    d = np.array([-3.0, 0.0, 1.0, 8.0, 5.0])
    first = paired_bootstrap(d, n_resamples=200, seed=11)
    second = paired_bootstrap(d, n_resamples=200, seed=11)
    np.testing.assert_array_equal(first["draws"], second["draws"])
    assert first["ci_low"] <= first["ci_high"]
    assert 0 < first["p_value"] <= 1


def test_identical_predictions_have_zero_difference():
    result = paired_bootstrap(np.zeros(10), n_resamples=200)
    assert result["observed"] == result["ci_low"] == result["ci_high"] == 0
    assert result["p_value"] == 1


def test_cluster_bootstrap_preserves_listing_weight():
    d = np.array([2.0, 2.0, 2.0, 10.0])
    groups = np.array(["A", "A", "A", "B"])
    result = cluster_bootstrap(d, groups, n_resamples=500)
    assert result["n_clusters"] == 2
    assert result["observed"] == 4.0
    # Draw AA -> 2, AB -> 4 (listing-weighted), BB -> 10.
    assert set(result["draws"]) <= {2.0, 4.0, 10.0}


def test_misaligned_predictions_are_rejected():
    with pytest.raises(ValueError, match="aligned"):
        paired_absolute_error_difference([1, 2], [1], [1, 2])
    with pytest.raises(ValueError, match="group"):
        cluster_bootstrap([1, 2], ["A"], n_resamples=10)
