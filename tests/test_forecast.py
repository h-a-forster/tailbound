"""Tests for all 4 point forecasters and Schwarzer & Niekum Appendix H oracles."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from tailbound.forecast import (
    exp_pot_fit,
    expected_std_normal_max,
    gpd_pot_fit,
    jones_fit,
    jones_forecast_from_top_k,
    lognormal_fit,
)
from tailbound.pivots import simulate_exp_max, simulate_exp_top_k_depths


def test_jones_hand_worked_10_point_example_and_eq4_sign() -> None:
    # Construct exact linear relationship y_i = a_true * x_i + b_true with b_true != 0.
    # For m = 99, Weibull positions S_i = i / 100 for i = 1..10.
    m = 99
    k = 10
    a_true = -0.8
    b_true = 2.5  # strictly nonzero so eq. 4 vs eq. 5 sign slip diverges massively
    y_top = np.log(np.arange(1, k + 1, dtype=np.float64) / float(m + 1))
    x_top = (y_top - b_true) / a_true  # descending because a_true < 0 and y_top increasing

    # Pad m - k lower scores strictly below x_top[-1]
    lower = np.linspace(x_top[-1] - 10.0, x_top[-1] - 0.1, m - k)
    scores = np.concatenate([lower, x_top])

    fit = jones_fit(scores, k=k)
    assert math.isclose(fit.a, a_true, rel_tol=1e-12)
    assert math.isclose(fit.b, b_true, rel_tol=1e-12)

    n = 10_000
    expected_eq4 = -(math.log(n) + b_true) / a_true
    wrong_eq5 = -(math.log(n) - b_true) / a_true
    pred = fit.forecast_psi(n)
    assert math.isclose(pred, expected_eq4, rel_tol=1e-12)
    assert abs(pred - wrong_eq5) > 5.0  # fails dramatically under eq. 5's printed sign

    # Check vectorised helper matches scalar JonesFit
    vec_pred = float(jones_forecast_from_top_k(x_top[None, :], m=m, n=n)[0])
    assert math.isclose(vec_pred, pred, rel_tol=1e-12)


def test_sn_appendix_h_oracle_k10_r10() -> None:
    """Schwarzer & Niekum Appendix H Fig. 12: mean(Q_hat - W_n) = 0.793 at (k=10, M=5000, R=10)."""
    k = 10
    m = 5000
    n = 50_000  # R = N / M = 10
    reps = 20_000
    rng = np.random.default_rng(20261121)

    _, top_k = simulate_exp_top_k_depths(k=k, m=m, n_draws=reps, rng=rng)
    w_n = simulate_exp_max(n=n, n_draws=reps, rng=rng)
    q_hat = jones_forecast_from_top_k(top_k, m=m, n=n)

    xi = q_hat - w_n
    mean_xi = float(np.mean(xi))
    se = float(np.std(xi, ddof=1) / math.sqrt(reps))
    assert abs(mean_xi - 0.793) <= 4.0 * se, f"mean_xi={mean_xi:.4f} (se={se:.4f}) vs 0.793"


def test_sn_appendix_h_oracle_10_44_891() -> None:
    """Schwarzer & Niekum Appendix H: at (k=10, M=44, N=891), mean = 1.00 and mean square = 10.4."""
    k = 10
    m = 44
    n = 891
    reps = 40_000
    rng = np.random.default_rng(20261122)

    _, top_k = simulate_exp_top_k_depths(k=k, m=m, n_draws=reps, rng=rng)
    w_n = simulate_exp_max(n=n, n_draws=reps, rng=rng)
    q_hat = jones_forecast_from_top_k(top_k, m=m, n=n)

    xi = q_hat - w_n
    mean_xi = float(np.mean(xi))
    se_mean = float(np.std(xi, ddof=1) / math.sqrt(reps))
    ms_xi = float(np.mean(xi * xi))
    se_ms = float(np.std(xi * xi, ddof=1) / math.sqrt(reps))

    # Tolerance: 4 SE around paper's 2-decimal / 1-decimal reported figures (1.00 and 10.4)
    assert abs(mean_xi - 1.00) <= 4.0 * se_mean + 0.015, f"mean={mean_xi:.4f} (se={se_mean:.4f})"
    assert abs(ms_xi - 10.4) <= 4.0 * se_ms + 0.15, f"ms={ms_xi:.4f} (se={se_ms:.4f})"


def test_lognormal_expected_max_matches_mc() -> None:
    n = 10_000
    quad_val = expected_std_normal_max(n)
    rng = np.random.default_rng(42)
    u = rng.uniform(1e-15, 1.0, size=100_000)
    mc = stats.norm.isf(-np.expm1(np.log(u) / n))
    se = float(np.std(mc, ddof=1) / math.sqrt(len(mc)))
    assert abs(quad_val - float(np.mean(mc))) <= 4.0 * se

    ln = lognormal_fit(rng.normal(loc=-2.0, scale=0.5, size=500))
    assert ln.forecast_psi_emax(n) > ln.forecast_psi_quantile(n)


def test_exp_pot_and_gpd_pot_recovery() -> None:
    rng = np.random.default_rng(99)
    # Exp(scale=2.0)
    exp_sample = 2.0 * rng.standard_exponential(size=2000)
    e_fit = exp_pot_fit(exp_sample, k=10)
    assert len(e_fit.excesses) == 9
    assert 0.5 < e_fit.sigma < 5.0

    # GPD on Beta(2, 2): bounded tail has true shape xi = -0.5
    beta_sample = rng.beta(2.0, 2.0, size=5000)
    g_fit = gpd_pot_fit(beta_sample, k_g=250)
    assert -0.75 < g_fit.xi < -0.25, f"Expected xi near -0.5 on Beta(2,2), got {g_fit.xi}"
