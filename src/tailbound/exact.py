"""Exact score transforms, distribution-free rank laws, and finite-pool max laws."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray


def logp_to_psi(log_p: ArrayLike) -> NDArray[np.float64] | float:
    """Compute elicitation score psi = -log(-log p) directly from log_p < 0.

    Working from log_p avoids float64 underflow of p = exp(log_p) on rare events.
    """
    arr = np.asarray(log_p, dtype=np.float64)
    scalar = arr.ndim == 0
    neg_log_p = -arr
    # Clamp strictly positive to avoid log(0) when log_p == 0 (p == 1).
    neg_log_p = np.maximum(neg_log_p, np.finfo(np.float64).tiny)
    psi = -np.log(neg_log_p)
    return float(psi) if scalar else psi


def p_to_psi(p: ArrayLike) -> NDArray[np.float64] | float:
    """Compute elicitation score psi = -log(-log p) for p in (0, 1)."""
    arr = np.asarray(p, dtype=np.float64)
    scalar = arr.ndim == 0
    clipped = np.clip(arr, np.finfo(np.float64).tiny, 1.0 - np.finfo(np.float64).eps)
    psi = -np.log(-np.log(clipped))
    return float(psi) if scalar else psi


def psi_to_logp(psi: ArrayLike) -> NDArray[np.float64] | float:
    """Inverse transform log p = -exp(-psi)."""
    arr = np.asarray(psi, dtype=np.float64)
    scalar = arr.ndim == 0
    # Guard against overflow in exp(-psi) for very negative psi.
    neg_psi = np.clip(-arr, -700.0, 700.0)
    log_p = -np.exp(neg_psi)
    log_p = np.where(arr < -700.0, -np.inf, log_p)
    log_p = np.where(arr > 700.0, 0.0, log_p)
    return float(log_p) if scalar else log_p


def psi_to_log10p(psi: ArrayLike) -> NDArray[np.float64] | float:
    """Inverse transform log10 p = -exp(-psi) / ln(10)."""
    log_p = psi_to_logp(psi)
    inv_ln10 = 1.0 / np.log(10.0)
    if isinstance(log_p, float):
        return log_p * inv_ln10
    return log_p * inv_ln10


def psi_to_p(psi: ArrayLike) -> NDArray[np.float64] | float:
    """Inverse transform p = exp(-exp(-psi))."""
    log_p = psi_to_logp(psi)
    if isinstance(log_p, float):
        return float(np.exp(log_p)) if np.isfinite(log_p) else 0.0
    return np.where(np.isfinite(log_p), np.exp(np.maximum(log_p, -745.0)), 0.0)


def rank_exceedance_prob(m: int, n: int) -> Fraction:
    """Exact continuous-score distribution-free P(W_n > V_m) = n / (n + m)."""
    if m <= 0 or n <= 0:
        raise ValueError("m and n must be positive integers")
    return Fraction(n, n + m)


def rank_lower_bound_prob(m: int, n: int, j: int) -> Fraction:
    """Exact continuous-score distribution-free P(W_n >= psi_(j)) for 1 <= j <= m."""
    if not (1 <= j <= m) or n <= 0:
        raise ValueError("Require 1 <= j <= m and n > 0")
    # P(W_n < psi_(j)) = C(m, j) / C(m + n, j) = prod_{i=0}^{j-1} (m - i) / (m + n - i)
    p_below = Fraction(1, 1)
    for i in range(j):
        p_below *= Fraction(m - i, m + n - i)
    return Fraction(1, 1) - p_below


def rank_exceedance_prob_finite_exact(
    pool_values: list[int | float | Fraction], m: int, n: int
) -> Fraction:
    """Exact tie-aware P(W_n > V_m) = sum_x P(V_m = x) (1 - F(x)^n) as a Fraction."""
    if m <= 0 or n <= 0:
        raise ValueError("m and n must be positive integers")
    p_size = len(pool_values)
    if p_size == 0:
        raise ValueError("pool_values must be non-empty")

    counts = Counter(pool_values)
    cum = 0
    total = Fraction(0, 1)
    for val in sorted(counts):
        f_prev = Fraction(cum, p_size)
        cum += counts[val]
        f_curr = Fraction(cum, p_size)
        p_vm_eq_val = f_curr**m - f_prev**m
        total += p_vm_eq_val * (Fraction(1, 1) - f_curr**n)
    return total


def rank_exceedance_prob_finite(sorted_pool: NDArray[np.float64], m: int, n: int) -> float:
    """Fast float64 tie-aware P(W_n > V_m) = sum_x (F(x)^m - F(x-)^m)(1 - F(x)^n)."""
    p_size = len(sorted_pool)
    if p_size == 0:
        raise ValueError("sorted_pool must be non-empty")
    _, counts = np.unique(sorted_pool, return_counts=True)
    cum = np.cumsum(counts)
    f_curr = cum / p_size
    f_prev = (cum - counts) / p_size
    # Use log1p / exp where helpful; direct power is accurate in float64 for large F(x) near 1.
    p_vm = np.power(f_curr, m) - np.power(f_prev, m)
    p_wn_gt = 1.0 - np.power(f_curr, n)
    return float(np.sum(p_vm * p_wn_gt))


def max_cdf_exact(
    pool_values: list[int | float | Fraction], x: int | float | Fraction, n: int
) -> Fraction:
    """Exact finite-pool P(W_n <= x) = F(x)^n as a Fraction."""
    if n <= 0:
        raise ValueError("n must be positive")
    p_size = len(pool_values)
    if p_size == 0:
        raise ValueError("pool_values must be non-empty")
    le_count = sum(1 for v in pool_values if v <= x)
    return Fraction(le_count, p_size) ** n


def pool_cdf(sorted_pool: NDArray[np.float64], x: ArrayLike) -> NDArray[np.float64] | float:
    """Empirical CDF F(x) = P(X <= x) on a sorted 1D pool array."""
    arr = np.asarray(x, dtype=np.float64)
    scalar = arr.ndim == 0
    idx = np.searchsorted(sorted_pool, arr, side="right")
    val = idx / float(len(sorted_pool))
    return float(val) if scalar else val


def pool_cdf_left(sorted_pool: NDArray[np.float64], x: ArrayLike) -> NDArray[np.float64] | float:
    """Left-limit empirical CDF F(x-) = P(X < x) on a sorted 1D pool array."""
    arr = np.asarray(x, dtype=np.float64)
    scalar = arr.ndim == 0
    idx = np.searchsorted(sorted_pool, arr, side="left")
    val = idx / float(len(sorted_pool))
    return float(val) if scalar else val


def exact_max_cdf(
    sorted_pool: NDArray[np.float64], x: ArrayLike, n: int
) -> NDArray[np.float64] | float:
    """Exact deployment maximum CDF P(W_n <= x) = F(x)^n."""
    f_val = pool_cdf(sorted_pool, x)
    if isinstance(f_val, float):
        return float(f_val**n)
    return np.power(f_val, n)


def exact_interval_coverage(
    sorted_pool: NDArray[np.float64],
    lower: ArrayLike,
    upper: ArrayLike,
    n: int,
) -> NDArray[np.float64] | float:
    """Exact conditional coverage P(L <= W_n <= U) = F(U)^n - F(L-)^n.

    Pass lower = -np.inf for a one-sided upper prediction bound (-inf, U].
    """
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    scalar = lo.ndim == 0 and hi.ndim == 0

    f_hi = np.searchsorted(sorted_pool, hi, side="right") / float(len(sorted_pool))
    f_lo_minus = np.searchsorted(sorted_pool, lo, side="left") / float(len(sorted_pool))
    # Handle -inf explicitly (searchsorted(-inf, side='left') is 0, +inf side='right' is P)
    cov = np.power(f_hi, n) - np.power(f_lo_minus, n)
    cov = np.where(lo > hi, 0.0, np.clip(cov, 0.0, 1.0))
    return float(cov) if scalar else cov


def exact_pool_quantile(sorted_pool: NDArray[np.float64], n: int) -> float:
    """Exact E1 truth Q(n) = inf{x : F(x) >= 1 - 1/n} via integer arithmetic."""
    if n <= 0:
        raise ValueError("n must be positive")
    p_size = len(sorted_pool)
    if p_size == 0:
        raise ValueError("sorted_pool must be non-empty")
    # Smallest 0-based index i with (i + 1) / P >= 1 - 1 / n  <=>  i + 1 >= ceil(P * (n - 1) / n)
    # Since ceil(P*(n-1)/n) = P - floor(P / n), i = P - (P // n) - 1.
    idx = p_size - (p_size // n) - 1
    idx = max(0, min(p_size - 1, idx))
    return float(sorted_pool[idx])


def pool_hit_max_prob(pool_size: int, n: int) -> float:
    """Probability 1 - (1 - 1/P)^n that W_n hits the top pool atom."""
    if pool_size <= 0 or n <= 0:
        raise ValueError("pool_size and n must be positive")
    return float(-np.expm1(n * np.log1p(-1.0 / pool_size)))
