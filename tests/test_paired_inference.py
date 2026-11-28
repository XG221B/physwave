"""Regression checks for the within-patient maximum across physical bands."""
from itertools import product

import numpy as np
import pytest

from physwave import paired_sign_flip_test


def test_paired_enumeration_matches_direct_studentized_max():
    x = np.random.default_rng(142).normal(size=(6, 7, 3))
    signs = np.asarray(list(product((-1., 1.), repeat=len(x))))
    flipped = signs[:, :, None, None] * x
    t = np.abs(flipped.mean(axis=1) / (flipped.std(axis=1, ddof=1) / np.sqrt(len(x))))
    result = paired_sign_flip_test(x)
    np.testing.assert_array_equal(result["p_band"], (t >= t[-1] - 1e-12).mean(axis=0))
    peak = t.max(axis=-1)
    np.testing.assert_array_equal(result["p_omnibus"], (peak >= peak[-1] - 1e-12).mean(axis=0))
    assert result["exact"] and result["patterns_evaluated"] == 32


def test_paired_zero_constant_and_monte_carlo_boundaries():
    x = np.ones((5, 2, 1))
    x[:, 0] = 0
    np.testing.assert_array_equal(paired_sign_flip_test(x)["p_omnibus"], [1, 1/16])
    a = paired_sign_flip_test(x, max_exact_patients=3, draws=29, seed=7)
    b = paired_sign_flip_test(x, max_exact_patients=3, draws=29, seed=7)
    assert not a["exact"] and a["patterns_evaluated"] == 29
    np.testing.assert_array_equal(a["p_band"], b["p_band"])
    assert a["p_band"][0, 0] == 1 and a["p_band"][1, 0] >= 1/30
    with pytest.raises(ValueError):
        paired_sign_flip_test(np.full((5,2,1), np.nan))
