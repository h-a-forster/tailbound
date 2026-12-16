"""Tests for all 9 interval methods (I1-I7, R1, R2) and exact sequential-binomial bootstrap."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from tailbound.forecast import exp_pot_fit, gpd_pot_fit
from tailbound.intervals import (
    CHI2_90,
    METHOD_ORDER,
    _bootstrap_top_k_exact,
    compute_all_intervals,
    interval_i4_exp_profile,
    interval_i5_gpd_profile,
    interval_i7_bayes_gpd,
)
from tailbound.pivots import PivotCache


def test_sequential_binomial_bootstrap_matches_naive_bootstrap() -> None:
    rng1 = np.random.default_rng(11)
    rng2 = np.random.default_rng(22)
    sample = rng1.standard_exponential(size=100)
    sorted_desc = np.sort(sample)[::-1]
    k = 10
    n_boot = 20_000

    fast_top_k = _bootstrap_top_k_exact(sorted_desc, k=k, n_boot=n_boot, rng=rng1)

    naive_idx = rng2.integers(0, len(sample), size=(n_boot, len(sample)))
    naive_res = sample[naive_idx]
    naive_top_k = np.sort(
        np.partition(naive_res, len(sample) - k, axis=1)[:, len(sample) - k :], axis=1
    )[:, ::-1]

    # Compare marginal distributions of 1st, 5th, and 10th order statistics
    for col in (0, 4, 9):
        ks = stats.ks_2samp(fast_top_k[:, col], naive_top_k[:, col])
        assert ks.pvalue > 0.01, f"col={col} KS p={ks.pvalue:.4f}"


def test_i4_closed_form_matches_profile_deviance_definition() -> None:
    rng = np.random.default_rng(55)
    sample = rng.standard_exponential(size=200)
    ef = exp_pot_fit(sample, k=10)
    n = 10_000
    iv = interval_i4_exp_profile(ef, n=n)

    c = math.log(n * ef.k / ef.m)
    n_e = len(ef.excesses)
    s_sum = ef.sum_excesses
    ll_max = -n_e * math.log(ef.sigma) - n_e

    for bound in (iv.e1_lower90, iv.e1_upper90):
        sigma = (bound - ef.u) / c
        ll = -n_e * math.log(sigma) - s_sum / sigma
        deviance = 2.0 * (ll_max - ll)
        assert abs(deviance - CHI2_90) < 1e-8


def test_all_nine_methods_ordered_and_finite() -> None:
    rng = np.random.default_rng(88)
    sample = rng.standard_exponential(size=300) - 4.0
    cache = PivotCache(cache_dir=None, n_draws=50_000, seed=123)
    pts, ivs = compute_all_intervals(
        sample,
        n=10_000,
        pivot_cache=cache,
        n_boot=500,
        n_bayes=1000,
        i7_grid_size=200,
        rng=rng,
    )
    assert set(ivs.keys()) == set(METHOD_ORDER)
    assert all(math.isfinite(v) for v in pts.values())

    for meth, res in ivs.items():
        assert math.isfinite(res.e1_lower90) and math.isfinite(res.e1_upper90), meth
        assert math.isfinite(res.e2_lower90) and math.isfinite(res.e2_upper90), meth
        assert res.e1_lower90 <= res.e1_upper90, meth
        assert res.e2_lower90 <= res.e2_upper90, meth
        assert res.e1_upper95 == res.e1_upper90, meth
        assert res.e2_upper95 == res.e2_upper90, meth


def test_i5_and_i7_respond_to_bounded_vs_exponential_tail() -> None:
    rng = np.random.default_rng(77)
    n = 10_000
    beta_sample = rng.beta(2.0, 2.0, size=1000)  # bounded above at 1.0
    g_fit = gpd_pot_fit(beta_sample)
    iv5 = interval_i5_gpd_profile(g_fit, n=n)
    iv7 = interval_i7_bayes_gpd(beta_sample, n=n, grid_size=200, n_samples=1500, rng=rng)
    assert iv5.e1_lower90 < 1.0 < iv5.e1_upper90 + 0.5
    assert iv7.e2_lower90 < 1.0
    assert iv7.e2_upper95 < 2.0  # bounded tail shouldn't blow up to infinity
