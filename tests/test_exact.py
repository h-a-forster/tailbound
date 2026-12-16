"""Tests for exact score transforms, distribution-free rank law, and finite-pool max law."""

from __future__ import annotations

import itertools
import math
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from tailbound.exact import (
    exact_interval_coverage,
    exact_max_cdf,
    exact_pool_quantile,
    logp_to_psi,
    max_cdf_exact,
    p_to_psi,
    psi_to_log10p,
    psi_to_logp,
    psi_to_p,
    rank_exceedance_prob,
    rank_exceedance_prob_finite,
    rank_exceedance_prob_finite_exact,
    rank_lower_bound_prob,
)


def test_score_transform_roundtrip_and_underflow_safety() -> None:
    log_ps = np.array([-1e-4, -0.5, -5.0, -50.0, -500.0, -2000.0])
    psis = logp_to_psi(log_ps)
    assert np.all(np.isfinite(psis))
    recovered = psi_to_logp(psis)
    np.testing.assert_allclose(recovered, log_ps, rtol=1e-12)

    p_vals = np.array([1e-12, 1e-6, 1e-2, 0.5, 0.99])
    np.testing.assert_allclose(psi_to_p(p_to_psi(p_vals)), p_vals, rtol=1e-11)
    np.testing.assert_allclose(psi_to_log10p(p_to_psi(p_vals)), np.log10(p_vals), rtol=1e-11)


def test_rankprob_cli_exact_fraction() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tailbound", "rankprob", "--m", "1000", "--n", "90000"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "90/91"
    assert rank_exceedance_prob(1000, 90000) == Fraction(90, 91)
    assert rank_exceedance_prob(1000, 50000) == Fraction(50, 51)


@pytest.mark.parametrize(("m", "n"), [(10, 90), (100, 900)])
def test_rank_law_matches_monte_carlo(m: int, n: int) -> None:
    exact = float(rank_exceedance_prob(m, n))
    rng = np.random.default_rng(2026 + m + n)
    reps = 40_000
    # Continuous draws: max of m Exp(1) vs max of n Exp(1)
    u_m = rng.uniform(1e-15, 1.0, size=reps)
    u_n = rng.uniform(1e-15, 1.0, size=reps)
    v_m = -np.log(-np.expm1(np.log(u_m) / m))
    w_n = -np.log(-np.expm1(np.log(u_n) / n))
    emp = float(np.mean(w_n > v_m))
    se = math.sqrt(exact * (1.0 - exact) / reps)
    assert abs(emp - exact) <= 4.0 * se


def test_rank_lower_bound_exact() -> None:
    # For j=1, P(W_n >= psi_(1)) = P(W_n > V_m) = n/(n+m) for continuous scores
    assert rank_lower_bound_prob(100, 900, 1) == Fraction(900, 1000)
    # Brute force check on small (m=3, n=2, j=2): P(W_2 < psi_(2)) = C(3,2)/C(5,2) = 3/10 => 7/10
    assert rank_lower_bound_prob(3, 2, 2) == Fraction(7, 10)


def test_rank_law_tie_aware_matches_bruteforce_7_atoms() -> None:
    # 7-atom pool with ties: {1, 1, 2, 3, 3, 3, 5}
    pool = [1, 1, 2, 3, 3, 3, 5]
    sorted_pool = np.array(pool, dtype=np.float64)

    for m in (1, 2, 3):
        for n in (1, 2, 3):
            total_outcomes = len(pool) ** (m + n)
            hits = 0
            # Enumerate all m-tuples and n-tuples via counts of max values
            vm_counts: dict[int, int] = {}
            for tup in itertools.product(pool, repeat=m):
                mx = max(tup)
                vm_counts[mx] = vm_counts.get(mx, 0) + 1
            wn_counts: dict[int, int] = {}
            for tup in itertools.product(pool, repeat=n):
                mx = max(tup)
                wn_counts[mx] = wn_counts.get(mx, 0) + 1
            for vm, cm in vm_counts.items():
                for wn, cn in wn_counts.items():
                    if wn > vm:
                        hits += cm * cn
            brute = Fraction(hits, total_outcomes)
            exact_f = rank_exceedance_prob_finite_exact(pool, m, n)
            assert exact_f == brute
            fast_f = rank_exceedance_prob_finite(sorted_pool, m, n)
            assert math.isclose(fast_f, float(brute), rel_tol=1e-12, abs_tol=1e-12)


def test_max_law_matches_bruteforce_7_atoms_with_ties() -> None:
    pool = [1, 1, 2, 3, 3, 3, 5]
    sorted_pool = np.array(pool, dtype=np.float64)

    for n in (1, 2, 3, 4):
        wn_counts: dict[int, int] = {}
        for tup in itertools.product(pool, repeat=n):
            mx = max(tup)
            wn_counts[mx] = wn_counts.get(mx, 0) + 1
        denom = len(pool) ** n
        for x in (0, 1, 2, 3, 4, 5, 6):
            brute = Fraction(sum(c for val, c in wn_counts.items() if val <= x), denom)
            exact_f = max_cdf_exact(pool, x, n)
            assert exact_f == brute
            fast_f = exact_max_cdf(sorted_pool, x, n)
            assert math.isclose(fast_f, float(brute), rel_tol=1e-12, abs_tol=1e-12)


def test_exact_interval_coverage_matches_200k_draws() -> None:
    rng = np.random.default_rng(777)
    # Pool with both distinct values and ties
    pool = np.sort(np.round(rng.standard_exponential(size=500), 2))
    n = 50
    lo, hi = 3.2, 5.1
    exact_cov = float(exact_interval_coverage(pool, lo, hi, n))

    # 200,000 seeded draws of W_50 from pool
    reps = 200_000
    u = rng.uniform(1e-15, 1.0, size=reps)
    idx = np.minimum(len(pool) - 1, np.floor(np.exp(np.log(u) / n) * len(pool)).astype(np.int64))
    w = pool[idx]
    emp_cov = float(np.mean((lo <= w) & (w <= hi)))
    se = math.sqrt(exact_cov * (1.0 - exact_cov) / reps)
    assert abs(emp_cov - exact_cov) <= 4.0 * se


def test_exact_pool_quantile() -> None:
    pool = np.arange(1, 11, dtype=np.float64)  # P = 10
    assert exact_pool_quantile(pool, 10) == 9.0  # F(9) = 0.9 >= 1 - 1/10
    assert exact_pool_quantile(pool, 3) == 7.0  # F(7) = 0.7 >= 2/3, F(6) = 0.6 < 2/3
    assert exact_pool_quantile(pool, 100) == 10.0  # F(10) = 1.0 >= 0.99
