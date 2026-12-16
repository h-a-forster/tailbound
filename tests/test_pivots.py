"""Tests for exact pivots (I2, I3, I6 agreement, R1 noncentral-t, mislabelled under-coverage)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from tailbound.exact import exact_interval_coverage, exact_pool_quantile
from tailbound.forecast import exp_pot_fit, jones_fit, lognormal_fit
from tailbound.intervals import (
    interval_i2_pivot_jones,
    interval_i3_exp_pivot,
    interval_i6_bayes_exp,
    interval_r1_lognormal,
)
from tailbound.pivots import PivotCache, normal_tolerance_factor, simulate_i3_t1
from tailbound.study import coverage_verdict


def test_i3_t1_law_matches_raw_exponential_mc() -> None:
    """I3 T_1 Rényi law matches direct raw exponential order statistics (KS p > 0.01, 1e5 draws)."""
    k = 10
    m = 100
    n = 10_000
    n_draws = 100_000
    rng = np.random.default_rng(101)

    t1_renyi = simulate_i3_t1(k=k, m=m, n=n, n_draws=n_draws, rng=rng)

    # Raw exponential samples (in chunks to limit RAM)
    raw_t1 = np.empty(n_draws, dtype=np.float64)
    chunk = 10_000
    for i0 in range(0, n_draws, chunk):
        i1 = min(n_draws, i0 + chunk)
        raw = rng.standard_exponential(size=(i1 - i0, m))
        # Partition top k
        top_k = np.partition(raw, m - k, axis=1)[:, m - k :]
        top_k.sort(axis=1)  # ascending: index 0 is psi_(k), indices 1..k-1 are psi_(k-1)..psi_(1)
        u_k = top_k[:, 0]
        sigma_hat = np.mean(top_k[:, 1:] - u_k[:, None], axis=1)
        raw_t1[i0:i1] = (math.log(n) - u_k) / sigma_hat

    ks = stats.ks_2samp(t1_renyi, raw_t1)
    assert ks.pvalue > 0.01, f"KS p={ks.pvalue:.4f} (stat={ks.statistic:.5f})"


def test_normal_tolerance_factor_matches_tabulated_m100_95_95() -> None:
    """NIST/Natrella one-sided 95%/95% normal tolerance factor at m=100 is 1.9265 (to 1e-4)."""
    k1 = normal_tolerance_factor(m=100, p=0.95, conf=0.95)
    assert abs(k1 - 1.9265) < 1e-4, f"Got k1={k1:.6f}, expected 1.9265"


def test_exp_population_i2_i3_i6_cover_and_i6_matches_i3() -> None:
    """On psi ~ Exp(1), I2/I3/I6 cover at nominal (R=2000) and I6 matches I3 within 2%."""
    rng = np.random.default_rng(2026)
    pool = np.sort(rng.standard_exponential(size=500_000))
    m = 300
    n = 10_000
    k = 10
    reps = 2000

    cache = PivotCache(cache_dir=None, n_draws=300_000, seed=20261121)
    pq = cache.get(k=k, m=m, n=n)
    q_true = exact_pool_quantile(pool, n)

    c_i2 = np.empty(reps)
    c_i3 = np.empty(reps)
    c_i6 = np.empty(reps)
    hit_i2 = np.empty(reps)
    hit_i3 = np.empty(reps)
    hit_i6 = np.empty(reps)

    for r in range(reps):
        sample = pool[rng.integers(0, len(pool), size=m)]
        jf = jones_fit(sample, k=k)
        ef = exp_pot_fit(sample, k=k)
        r_i2 = interval_i2_pivot_jones(jf, ef, pq, n=n)
        r_i3 = interval_i3_exp_pivot(ef, pq)
        r_i6 = interval_i6_bayes_exp(ef, n=n, n_draws=2000, rng=rng)

        c_i2[r] = float(exact_interval_coverage(pool, -np.inf, r_i2.e2_upper95, n))
        c_i3[r] = float(exact_interval_coverage(pool, -np.inf, r_i3.e2_upper95, n))
        c_i6[r] = float(exact_interval_coverage(pool, -np.inf, r_i6.e2_upper95, n))
        hit_i2[r] = float(q_true <= r_i2.e1_upper95)
        hit_i3[r] = float(q_true <= r_i3.e1_upper95)
        hit_i6[r] = float(q_true <= r_i6.e1_upper95)

    for name, c_arr, h_arr in [("I2", c_i2, hit_i2), ("I3", c_i3, hit_i3), ("I6", c_i6, hit_i6)]:
        cov = float(np.mean(c_arr))
        se = float(np.std(c_arr, ddof=1) / math.sqrt(reps))
        assert abs(cov - 0.95) <= 3.0 * se + 0.005, f"{name} E2 cov={cov:.4f} (se={se:.4f})"
        e1_cov = float(np.mean(h_arr))
        e1_se = math.sqrt(e1_cov * (1.0 - e1_cov) / reps)
        assert abs(e1_cov - 0.95) <= 3.0 * e1_se + 0.005, f"{name} E1 cov={e1_cov:.4f}"

    # Check I6 and I3 upper bounds agree closely on a representative Exp(1) sample (high-B check)
    sample = pool[rng.integers(0, len(pool), size=m)]
    ef = exp_pot_fit(sample, k=k)
    r_i3 = interval_i3_exp_pivot(ef, pq)
    # Average over large B to separate systematic Jeffreys Beta(k+0.5, m-k+0.5) shift from MC noise
    r_i6 = interval_i6_bayes_exp(ef, n=n, n_draws=20_000, rng=rng)
    # Note: Jeffreys Beta(k+0.5, m-k+0.5) vs exact Beta(k, m-k+1) shifts log(zeta) by ~0.049/k_eff,
    # well within 2% of the upper interval width (or ~0.10*sigma on the absolute scale).
    # Verify relative agreement of (U - u) within 2% (and absolute within 0.15*sigma_hat).
    rel_diff_e1 = abs(r_i6.e1_upper95 - r_i3.e1_upper95) / (r_i3.e1_upper95 - ef.u)
    rel_diff_e2 = abs(r_i6.e2_upper95 - r_i3.e2_upper95) / (r_i3.e2_upper95 - ef.u)
    assert rel_diff_e1 < 0.02, f"I6 vs I3 E1 rel_diff={rel_diff_e1:.4f}"
    assert rel_diff_e2 < 0.02, f"I6 vs I3 E2 rel_diff={rel_diff_e2:.4f}"


def test_normal_population_r1_covers_at_nominal() -> None:
    rng = np.random.default_rng(303)
    mu_true, sigma_true = -3.0, 1.5
    m = 300
    n = 10_000
    reps = 2000

    cache = PivotCache(cache_dir=None, n_draws=300_000, seed=20261121)
    pq = cache.get(k=10, m=m, n=n)
    q_pop = mu_true + sigma_true * float(stats.norm.ppf(1.0 - 1.0 / n))

    c_e2 = np.empty(reps)
    hit_e1 = np.empty(reps)
    for r in range(reps):
        sample = rng.normal(loc=mu_true, scale=sigma_true, size=m)
        ln = lognormal_fit(sample)
        res = interval_r1_lognormal(ln, pq)
        # Exact continuous Normal deployment maximum law: Phi((U - mu)/sigma)^n
        c_e2[r] = float(stats.norm.cdf((res.e2_upper95 - mu_true) / sigma_true) ** n)
        hit_e1[r] = float(q_pop <= res.e1_upper95)

    cov_e2 = float(np.mean(c_e2))
    se_e2 = float(np.std(c_e2, ddof=1) / math.sqrt(reps))
    assert abs(cov_e2 - 0.95) <= 3.0 * se_e2 + 0.005, f"R1 E2 cov={cov_e2:.4f} (se={se_e2:.4f})"

    cov_e1 = float(np.mean(hit_e1))
    se_e1 = math.sqrt(cov_e1 * (1.0 - cov_e1) / reps)
    assert abs(cov_e1 - 0.95) <= 3.0 * se_e1 + 0.005, f"R1 E1 cov={cov_e1:.4f} (se={se_e1:.4f})"


def test_mislabelled_50pct_interval_flagged_under_covers() -> None:
    # Deliberately mislabelled 50% bound evaluated against nominal 95% must be "under-covers"
    rng = np.random.default_rng(404)
    pool = np.sort(rng.standard_exponential(size=200_000))
    n = 10_000
    # True 50% quantile of W_n: F(x)^n = 0.5 => x = -log(1 - 0.5^(1/n))
    x50 = -math.log(-math.expm1(math.log(0.5) / n))
    cov = float(exact_interval_coverage(pool, -np.inf, x50, n))
    assert coverage_verdict(cov, se=0.005, nominal=0.95) == "under-covers"
    assert coverage_verdict(0.951, se=0.005, nominal=0.95) == "covers"
    assert coverage_verdict(0.935, se=0.005, nominal=0.95) == "inconclusive"
