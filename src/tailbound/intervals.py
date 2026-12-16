"""All nine confidence/prediction interval methods (I1-I7, R1, R2) for E1 and E2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, stats

from tailbound.forecast import (
    ExpPotFit,
    GpdPotFit,
    JonesFit,
    LogNormalFit,
    exp_pot_fit,
    gpd_k_exceedances,
    gpd_pot_fit,
    jones_fit,
    jones_forecast_from_top_k,
    lognormal_fit,
)
from tailbound.pivots import PivotCache, PivotQuantiles

Z_95 = float(stats.norm.ppf(0.95))
CHI2_90 = Z_95 * Z_95  # 2.705543454095414

METHOD_ORDER = ("I1", "I2", "I3", "I4", "I5", "I6", "I7", "R1", "R2")


@dataclass(frozen=True)
class IntervalResult:
    """Two-sided 90% and one-sided 95% upper intervals for E1 (Q(n)) and E2 (W_n)."""

    method: str
    e1_lower90: float
    e1_upper90: float
    e1_upper95: float
    e2_lower90: float
    e2_upper90: float
    e2_upper95: float
    e2_label: str  # "PI", "predictive", or "CI used as PI"


def _bootstrap_top_k_exact(
    sorted_desc: NDArray[np.float64],
    k: int,
    n_boot: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Exact top-k order statistics of n_boot uniform resamples of size m (with replacement).

    Uses sequential binomial draws from the sorted descending sample, mathematically
    identical to sampling m indices with replacement and taking the top k, in O(B * k) time.
    """
    m = len(sorted_desc)
    out = np.empty((n_boot, k), dtype=np.float64)
    filled = np.zeros(n_boot, dtype=np.int32)
    rem_draws = np.full(n_boot, m, dtype=np.int64)
    active = np.arange(n_boot, dtype=np.int64)

    for j in range(m):
        if len(active) == 0:
            break
        rem_bins = m - j
        if rem_bins == 1:
            counts = rem_draws[active]
        else:
            counts = rng.binomial(rem_draws[active], 1.0 / float(rem_bins))

        rem_draws[active] -= counts
        has_hit = counts > 0
        if np.any(has_hit):
            hit_idx = active[has_hit]
            hit_cnt = counts[has_hit]
            val = sorted_desc[j]
            # Fill each hit row up to k entries
            max_c = int(np.max(hit_cnt))
            for step in range(max_c):
                mask = (hit_cnt > step) & (filled[hit_idx] < k)
                if not np.any(mask):
                    break
                rows = hit_idx[mask]
                out[rows, filled[rows]] = val
                filled[rows] += 1

        active = active[filled[active] < k]

    return out


def interval_i1_bootstrap(
    scores: ArrayLike,
    n: int,
    k: int = 10,
    n_boot: int = 2000,
    rng: np.random.Generator | None = None,
) -> IntervalResult:
    """I1: Nonparametric percentile bootstrap (B=2000) of the Jones forecast."""
    arr = np.asarray(scores, dtype=np.float64)
    m = len(arr)
    if rng is None:
        rng = np.random.default_rng()
    sorted_desc = np.sort(arr)[::-1]
    top_k_boot = _bootstrap_top_k_exact(sorted_desc, k=k, n_boot=n_boot, rng=rng)
    q_boot = jones_forecast_from_top_k(top_k_boot, m=m, n=n)
    lo, hi = np.quantile(q_boot, [0.05, 0.95])
    lo_f, hi_f = float(lo), float(hi)
    return IntervalResult(
        method="I1",
        e1_lower90=lo_f,
        e1_upper90=hi_f,
        e1_upper95=hi_f,
        e2_lower90=lo_f,
        e2_upper90=hi_f,
        e2_upper95=hi_f,
        e2_label="CI used as PI",
    )


def interval_i2_pivot_jones(
    j_fit: JonesFit,
    e_fit: ExpPotFit,
    pq: PivotQuantiles,
    n: int,
) -> IntervalResult:
    """I2: Pivot-calibrated Jones: Q_hat_J - sigma_hat * quantiles(J)."""
    q_j = j_fit.forecast_psi(n)
    s = e_fit.sigma
    e1_lo = q_j - s * pq.i2_e1_q95
    e1_hi = q_j - s * pq.i2_e1_q05
    e2_lo = q_j - s * pq.i2_e2_q95
    e2_hi = q_j - s * pq.i2_e2_q05
    return IntervalResult(
        method="I2",
        e1_lower90=float(e1_lo),
        e1_upper90=float(e1_hi),
        e1_upper95=float(e1_hi),
        e2_lower90=float(e2_lo),
        e2_upper90=float(e2_hi),
        e2_upper95=float(e2_hi),
        e2_label="PI",
    )


def interval_i3_exp_pivot(
    e_fit: ExpPotFit,
    pq: PivotQuantiles,
) -> IntervalResult:
    """I3: Exponential POT exact pivot: psi_(k) + sigma_hat * quantiles(T)."""
    u = e_fit.u
    s = e_fit.sigma
    e1_lo = u + s * pq.i3_e1_q05
    e1_hi = u + s * pq.i3_e1_q95
    e2_lo = u + s * pq.i3_e2_q05
    e2_hi = u + s * pq.i3_e2_q95
    return IntervalResult(
        method="I3",
        e1_lower90=float(e1_lo),
        e1_upper90=float(e1_hi),
        e1_upper95=float(e1_hi),
        e2_lower90=float(e2_lo),
        e2_upper90=float(e2_hi),
        e2_upper95=float(e2_hi),
        e2_label="PI",
    )


@lru_cache(maxsize=64)
def _exp_profile_ratios(n_e: int, chi2_cut: float = CHI2_90) -> tuple[float, float]:
    """Solve r - 1 - log(r) = chi2_cut / (2 * n_e) for 0 < r_low < 1 < r_high."""
    rhs = chi2_cut / (2.0 * float(n_e))
    r_low = float(optimize.brentq(lambda r: r - 1.0 - math.log(r) - rhs, 1e-12, 1.0))
    # Find upper bracket
    hi = 2.0
    while hi - 1.0 - math.log(hi) < rhs:
        hi *= 2.0
    r_high = float(optimize.brentq(lambda r: r - 1.0 - math.log(r) - rhs, 1.0, hi))
    return r_low, r_high


def interval_i4_exp_profile(e_fit: ExpPotFit, n: int) -> IntervalResult:
    """I4: Profile likelihood, exponential POT return level x_n = u + sigma*log(n*k/m)."""
    c = math.log(n * e_fit.k / float(e_fit.m))
    if e_fit.sigma <= 0.0 or c <= 0.0:
        x_hat = e_fit.forecast_psi(n)
        return IntervalResult(
            method="I4",
            e1_lower90=x_hat,
            e1_upper90=x_hat,
            e1_upper95=x_hat,
            e2_lower90=x_hat,
            e2_upper90=x_hat,
            e2_upper95=x_hat,
            e2_label="CI used as PI",
        )
    r_low, r_high = _exp_profile_ratios(len(e_fit.excesses))
    lo = e_fit.u + c * (e_fit.sigma / r_high)
    hi = e_fit.u + c * (e_fit.sigma / r_low)
    return IntervalResult(
        method="I4",
        e1_lower90=float(lo),
        e1_upper90=float(hi),
        e1_upper95=float(hi),
        e2_lower90=float(lo),
        e2_upper90=float(hi),
        e2_upper95=float(hi),
        e2_label="CI used as PI",
    )


def _gpd_profile_ll_at_return_excess(
    excesses: NDArray[np.float64],
    e_max: float,
    y_n: float,
    log_mr: float,
    xi_grid_base: NDArray[np.float64],
    xi_min: float = -0.8,
    xi_max: float = 3.0,
) -> float:
    """Maximize GPD log-likelihood over xi at fixed return-level excess y_n = x_n - u > 0."""
    if y_n <= 0.0:
        return -math.inf
    n_e = len(excesses)

    # Support constraint: 1 + (e_max / y_n) * (m_r^xi - 1) > 0
    if y_n < e_max:
        ratio = 1.0 - y_n / e_max
        xi_lo = xi_min if ratio <= 0.0 else max(xi_min, math.log(ratio) / log_mr + 1e-6)
    else:
        xi_lo = xi_min

    if xi_lo >= xi_max:
        return -math.inf

    # Filter base grid to valid xi range and add endpoints near xi_lo
    xis = xi_grid_base[(xi_grid_base >= xi_lo) & (xi_grid_base <= xi_max)]
    if len(xis) == 0:
        xis = np.linspace(xi_lo, xi_max, 25)
    elif xis[0] > xi_lo + 1e-4:
        xis = np.concatenate([np.array([xi_lo]), xis])

    def eval_xis(xi_arr: NDArray[np.float64]) -> NDArray[np.float64]:
        # sigma(xi, y_n) = xi * y_n / (exp(xi * log_mr) - 1)
        arg = xi_arr * log_mr
        near_zero = np.abs(xi_arr) < 1e-6
        # Safe expm1
        safe_arg = np.where(near_zero, 1.0, np.clip(arg, -700.0, 700.0))
        expm1_val = np.where(near_zero, 1.0, np.expm1(safe_arg))
        sigma = np.where(near_zero, y_n / log_mr, xi_arr * y_n / expm1_val)

        # Compute z = 1 + (xi / sigma) * e = 1 + (expm1(xi * log_mr) / y_n) * e
        tau = np.where(near_zero, 0.0, expm1_val / y_n)
        mat = 1.0 + tau[:, None] * excesses[None, :]
        valid = (sigma > 0.0) & np.all(mat > 0.0, axis=1)

        ll = np.full(len(xi_arr), -np.inf, dtype=np.float64)
        if not np.any(valid):
            return ll

        v_idx = np.flatnonzero(valid)
        v_xi = xi_arr[v_idx]
        v_sig = sigma[v_idx]
        v_nz = near_zero[v_idx]
        v_mat = mat[v_idx]

        # Non-zero xi branch
        sum_log = np.sum(np.log(v_mat), axis=1)
        ll_nz = -n_e * np.log(v_sig) - (1.0 + 1.0 / np.where(v_nz, 1.0, v_xi)) * sum_log
        # Near-zero xi branch (exponential)
        s1 = float(np.sum(excesses))
        ll_z = -n_e * np.log(v_sig) - s1 / v_sig
        ll[v_idx] = np.where(v_nz, ll_z, ll_nz)
        return ll

    ll_vals = eval_xis(xis)
    best_i = int(np.argmax(ll_vals))
    best_ll = float(ll_vals[best_i])
    if not math.isfinite(best_ll):
        return -math.inf

    # Local quadratic/grid refinement around best_i (2 stages, 11 points each -> <1e-5 accuracy)
    lo = float(xis[max(0, best_i - 1)])
    hi = float(xis[min(len(xis) - 1, best_i + 1)])
    for _ in range(2):
        if hi - lo <= 1e-6:
            break
        fine = np.linspace(lo, hi, 11)
        f_ll = eval_xis(fine)
        bi = int(np.argmax(f_ll))
        if float(f_ll[bi]) > best_ll:
            best_ll = float(f_ll[bi])
        lo = float(fine[max(0, bi - 1)])
        hi = float(fine[min(len(fine) - 1, bi + 1)])

    return best_ll


_I5_XI_GRID = np.linspace(-0.8, 3.0, 55)


def interval_i5_gpd_profile(g_fit: GpdPotFit, n: int) -> IntervalResult:
    """I5: Profile likelihood, GPD POT return level with chi2_1 (0.90) / signed-root cut-off."""
    u = g_fit.u
    e = g_fit.excesses
    m_r = n * g_fit.zeta
    if g_fit.sigma <= 0.0 or m_r <= 1.0 or float(np.max(e)) <= 1e-15:
        x_hat = g_fit.forecast_psi(n)
        return IntervalResult(
            method="I5",
            e1_lower90=x_hat,
            e1_upper90=x_hat,
            e1_upper95=x_hat,
            e2_lower90=x_hat,
            e2_upper90=x_hat,
            e2_upper95=x_hat,
            e2_label="CI used as PI",
        )

    e_max = float(np.max(e))
    log_mr = math.log(m_r)
    y_hat = g_fit.forecast_psi(n) - u
    if not math.isfinite(y_hat) or y_hat <= 0.0:
        y_hat = float(np.mean(e)) * log_mr

    # Ensure ll_max is at least profile_ll(y_hat) to prevent negative deviance from grid diff
    ll_at_hat = _gpd_profile_ll_at_return_excess(e, e_max, y_hat, log_mr, _I5_XI_GRID)
    ll_max = max(g_fit.loglik, ll_at_hat)
    target_ll = ll_max - 0.5 * CHI2_90

    def diff(y_val: float) -> float:
        return _gpd_profile_ll_at_return_excess(e, e_max, y_val, log_mr, _I5_XI_GRID) - target_ll

    # Upper bound: expand right from y_hat
    hi_y = y_hat
    max_y = max(y_hat * 1e4, e_max * 1e4, 500.0)
    step = max(y_hat * 0.5, float(np.mean(e)))
    found_hi = False
    for _ in range(45):
        cand = hi_y + step
        if cand > max_y:
            cand = max_y
        if diff(cand) < 0.0:
            hi_y = cand
            found_hi = True
            break
        hi_y = cand
        step *= 2.0
        if hi_y >= max_y:
            break

    if found_hi:
        u_excess = float(optimize.brentq(diff, y_hat, hi_y, xtol=1e-4, rtol=1e-4, maxiter=40))
    else:
        u_excess = max_y

    # Lower bound: shrink left from y_hat toward 0
    lo_y = y_hat * 0.5
    found_lo = False
    for _ in range(30):
        if diff(lo_y) < 0.0:
            found_lo = True
            break
        lo_y *= 0.5
        if lo_y < 1e-8 * max(1.0, y_hat):
            break

    if found_lo:
        l_excess = float(optimize.brentq(diff, lo_y, y_hat, xtol=1e-4, rtol=1e-4, maxiter=40))
    else:
        l_excess = 0.0

    lo = u + l_excess
    hi = u + u_excess
    return IntervalResult(
        method="I5",
        e1_lower90=float(lo),
        e1_upper90=float(hi),
        e1_upper95=float(hi),
        e2_lower90=float(lo),
        e2_upper90=float(hi),
        e2_upper95=float(hi),
        e2_label="CI used as PI",
    )


def _solve_predictive_quantiles_exp(
    u: float,
    sigmas: NDArray[np.float64],
    zetas: NDArray[np.float64],
    n: int,
    probs: tuple[float, float] = (0.05, 0.95),
) -> tuple[float, float]:
    """Solve posterior predictive CDF mean_b (1 - zeta_b * exp(-(x - u)/sigma_b))^n = q."""

    def pred_cdf(x: float) -> float:
        exc = zetas * np.exp(-np.clip((x - u) / sigmas, -700.0, 700.0))
        exc = np.clip(exc, 0.0, 1.0 - 1e-16)
        # (1 - exc)^n = exp(n * log1p(-exc))
        log_cdf = n * np.log1p(-exc)
        return float(np.mean(np.exp(np.maximum(log_cdf, -745.0))))

    # Initial rough scale from median sigma
    med_s = float(np.median(sigmas))
    med_z = float(np.median(zetas))
    center = u + med_s * math.log(max(1.01, n * med_z))
    span = max(med_s * 5.0, 1.0)

    out: list[float] = []
    for q in probs:
        lo = center - span
        step_lo = span
        for _ in range(30):
            if pred_cdf(lo) <= q:
                break
            lo -= step_lo
            step_lo *= 2.0
        hi = center + span
        step_hi = span
        for _ in range(30):
            if pred_cdf(hi) >= q:
                break
            hi += step_hi
            step_hi *= 2.0
        if pred_cdf(lo) >= q:
            out.append(lo)
        elif pred_cdf(hi) <= q:
            out.append(hi)
        else:
            root = float(
                optimize.brentq(
                    lambda x, target_q=q: pred_cdf(x) - target_q,
                    lo,
                    hi,
                    xtol=1e-5,
                    rtol=1e-5,
                    maxiter=50,
                )
            )
            out.append(root)
    return out[0], out[1]


def interval_i6_bayes_exp(
    e_fit: ExpPotFit,
    n: int,
    n_draws: int = 4000,
    rng: np.random.Generator | None = None,
) -> IntervalResult:
    """I6: Bayesian exponential POT.

    Prior pi(sigma) ~ 1/sigma => sigma | e ~ InvGamma(k - 1, sum(e));
    zeta = S(u) ~ Beta(k + 0.5, m - k + 0.5); 4000 draws.
    """
    if rng is None:
        rng = np.random.default_rng()
    u = e_fit.u
    s_sum = e_fit.sum_excesses
    if s_sum <= 1e-15:
        return IntervalResult(
            method="I6",
            e1_lower90=u,
            e1_upper90=u,
            e1_upper95=u,
            e2_lower90=u,
            e2_upper90=u,
            e2_upper95=u,
            e2_label="predictive",
        )

    k = e_fit.k
    m = e_fit.m
    g = rng.gamma(shape=float(k - 1), scale=1.0, size=n_draws)
    sigmas = s_sum / g
    zetas = rng.beta(float(k) + 0.5, float(m - k) + 0.5, size=n_draws)

    # E1 credible interval: Q(n) = u + sigma * log(n * zeta)
    q_draws = u + sigmas * np.log(n * zetas)
    e1_lo, e1_hi = np.quantile(q_draws, [0.05, 0.95])

    # E2 posterior predictive interval via exact Rao-Blackwellized mixture CDF
    e2_lo, e2_hi = _solve_predictive_quantiles_exp(u, sigmas, zetas, n)
    return IntervalResult(
        method="I6",
        e1_lower90=float(e1_lo),
        e1_upper90=float(e1_hi),
        e1_upper95=float(e1_hi),
        e2_lower90=float(e2_lo),
        e2_upper90=float(e2_hi),
        e2_upper95=float(e2_hi),
        e2_label="predictive",
    )


def _solve_predictive_quantiles_gpd(
    u: float,
    sigmas: NDArray[np.float64],
    xis: NDArray[np.float64],
    zetas: NDArray[np.float64],
    n: int,
    probs: tuple[float, float] = (0.05, 0.95),
) -> tuple[float, float]:
    """Solve GPD predictive CDF mean_s (1 - zeta_s * S_GPD(x - u; sigma_s, xi_s))^n = q."""
    near_zero = np.abs(xis) < 1e-6
    safe_xi = np.where(near_zero, 1.0, xis)
    inv_xi = 1.0 / safe_xi

    def pred_cdf(x: float) -> float:
        y = x - u
        if y <= 0.0:
            # Below threshold u: conservatively bound by (1 - zeta)^n
            log_cdf = n * np.log1p(-np.clip(zetas, 0.0, 1.0 - 1e-16))
            return float(np.mean(np.exp(np.maximum(log_cdf, -745.0))))
        # GPD survival S_GPD(y) = (1 + xi * y / sigma)_+^{-1/xi}
        base = 1.0 + xis * (y / sigmas)
        alive = base > 0.0
        # For xi < 0 and base <= 0, survival = 0 => (1 - 0)^n = 1
        surv = np.zeros_like(sigmas)
        if np.any(alive):
            log_s_nz = -inv_xi[alive] * np.log(base[alive])
            log_s_z = -(y / sigmas[alive])
            log_s = np.where(near_zero[alive], log_s_z, log_s_nz)
            surv[alive] = np.exp(np.clip(log_s, -745.0, 0.0))
        exc = np.clip(zetas * surv, 0.0, 1.0 - 1e-16)
        log_cdf = n * np.log1p(-exc)
        return float(np.mean(np.exp(np.maximum(log_cdf, -745.0))))

    # Initial bracket from sampled E1 quantiles
    log_nz = np.log(n * zetas)
    arg = xis * log_nz
    factor = np.where(
        near_zero,
        log_nz,
        np.expm1(np.clip(arg, -700.0, 700.0)) / safe_xi,
    )
    q_est = u + sigmas * factor
    med_q = float(np.median(q_est))
    q95_est = float(np.quantile(q_est, 0.95))
    med_s = float(np.median(sigmas))

    out: list[float] = []
    for q in probs:
        lo = u
        if pred_cdf(lo) >= q:
            # Extremely rare case where threshold itself is above quantile
            out.append(u)
            continue
        hi = max(q95_est + 4.0 * med_s, med_q + 4.0 * med_s, u + 1.0)
        step = max(hi - u, 1.0)
        for _ in range(45):
            if pred_cdf(hi) >= q:
                break
            lo = hi
            hi += step
            step *= 2.0
            if hi > u + 1e7:
                break
        if pred_cdf(hi) < q:
            out.append(hi)
        else:
            root = float(
                optimize.brentq(
                    lambda x, target_q=q: pred_cdf(x) - target_q,
                    lo,
                    hi,
                    xtol=1e-4,
                    rtol=1e-4,
                    maxiter=50,
                )
            )
            out.append(root)
    return out[0], out[1]


def interval_i7_bayes_gpd(
    scores: ArrayLike,
    n: int,
    k_g: int | None = None,
    grid_size: int = 400,
    n_samples: int = 4000,
    rng: np.random.Generator | None = None,
    g_fit: GpdPotFit | None = None,
) -> IntervalResult:
    """I7: Bayesian GPD POT on a deterministic 400x400 grid over (log sigma, xi).

    Prior: xi ~ N(0, 0.25^2), pi(sigma) ~ 1/sigma (flat on log sigma),
    zeta ~ Beta(k_g + 0.5, m - k_g + 0.5).
    """
    if rng is None:
        rng = np.random.default_rng()

    if g_fit is not None:
        u = g_fit.u
        e = g_fit.excesses
        k_use = g_fit.k_g
        m = g_fit.m
    else:
        arr = np.asarray(scores, dtype=np.float64)
        m = len(arr)
        k_use = gpd_k_exceedances(m) if k_g is None else k_g
        n_top = k_use + 1
        top = np.sort(np.partition(arr, m - n_top)[m - n_top :] if n_top < m else arr.copy())[::-1]
        u = float(top[k_use])
        e = np.maximum(top[:k_use] - u, 0.0)

    e_mean = float(np.mean(e))
    e_max = float(np.max(e))
    n_e = len(e)
    if e_mean <= 1e-15 or e_max <= 1e-15:
        return IntervalResult(
            method="I7",
            e1_lower90=u,
            e1_upper90=u,
            e1_upper95=u,
            e2_lower90=u,
            e2_upper90=u,
            e2_upper95=u,
            e2_label="predictive",
        )

    # Deterministic 400x400 grid on (log_sigma, xi)
    log_s_center = math.log(e_mean)
    log_s_grid = np.linspace(log_s_center - 4.0, log_s_center + 4.0, grid_size, dtype=np.float64)
    xi_grid = np.linspace(-1.0, 1.25, grid_size, dtype=np.float64)
    s_grid = np.exp(log_s_grid)

    # Prior on xi: N(0, 0.25^2)
    log_prior_xi = -0.5 * (xi_grid / 0.25) ** 2
    near_zero_xi = np.abs(xi_grid) < 1e-6
    safe_xi = np.where(near_zero_xi, 1.0, xi_grid)
    mult_xi = -(1.0 + 1.0 / safe_xi)
    s1 = float(np.sum(e))

    # Evaluate log-posterior in chunks of rows to keep cache footprint small and fast
    log_post = np.full((grid_size, grid_size), -np.inf, dtype=np.float64)
    chunk_rows = 25
    for r0 in range(0, grid_size, chunk_rows):
        r1 = min(grid_size, r0 + chunk_rows)
        s_c = s_grid[r0:r1]  # (R,)
        ls_c = log_s_grid[r0:r1]  # (R,)
        tau = xi_grid[None, :] / s_c[:, None]  # (R, G)
        valid = (1.0 + tau * e_max) > 0.0  # (R, G)

        if not np.any(valid):
            continue
        vr, vc = np.nonzero(valid)
        tau_v = tau[vr, vc]  # (V,)
        # Compute sum_i log(1 + tau_v * e_i)
        sum_log = np.sum(np.log1p(tau_v[:, None] * e[None, :]), axis=1)

        nz_v = near_zero_xi[vc]
        ll_nz = -n_e * ls_c[vr] + mult_xi[vc] * sum_log
        ll_z = -n_e * ls_c[vr] - s1 / s_c[vr]
        ll_v = np.where(nz_v, ll_z, ll_nz) + log_prior_xi[vc]
        log_post[r0 + vr, vc] = ll_v

    max_lp = float(np.max(log_post))
    if not math.isfinite(max_lp):
        return IntervalResult(
            method="I7",
            e1_lower90=u,
            e1_upper90=u,
            e1_upper95=u,
            e2_lower90=u,
            e2_upper90=u,
            e2_upper95=u,
            e2_label="predictive",
        )

    weights = np.exp(log_post - max_lp).ravel()
    weights /= np.sum(weights)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0

    # Stratified draw from exact 400x400 posterior, shuffled to pair with independent zeta
    u_strat = (
        np.arange(n_samples, dtype=np.float64) + rng.uniform(0.0, 1.0, size=n_samples)
    ) / float(n_samples)
    flat_idx = np.searchsorted(cdf, u_strat)
    flat_idx = np.minimum(flat_idx, grid_size * grid_size - 1)
    rng.shuffle(flat_idx)
    row_idx = flat_idx // grid_size
    col_idx = flat_idx % grid_size

    sigmas = s_grid[row_idx]
    xis = xi_grid[col_idx]
    zetas = rng.beta(float(k_use) + 0.5, float(m - k_use) + 0.5, size=n_samples)

    # E1 credible interval
    log_nz = np.log(n * zetas)
    nz_s = np.abs(xis) < 1e-6
    safe_x = np.where(nz_s, 1.0, xis)
    factor = np.where(nz_s, log_nz, np.expm1(np.clip(xis * log_nz, -700.0, 700.0)) / safe_x)
    q_draws = u + sigmas * factor
    e1_lo, e1_hi = np.quantile(q_draws, [0.05, 0.95])

    # E2 posterior predictive interval
    e2_lo, e2_hi = _solve_predictive_quantiles_gpd(u, sigmas, xis, zetas, n)
    return IntervalResult(
        method="I7",
        e1_lower90=float(e1_lo),
        e1_upper90=float(e1_hi),
        e1_upper95=float(e1_hi),
        e2_lower90=float(e2_lo),
        e2_upper90=float(e2_hi),
        e2_upper95=float(e2_hi),
        e2_label="predictive",
    )


def interval_r1_lognormal(ln_fit: LogNormalFit, pq: PivotQuantiles) -> IntervalResult:
    """R1: Log-normal exact interval (noncentral-t tolerance factor for E1, pivot for E2)."""
    mu = ln_fit.mu
    s = ln_fit.sigma
    e1_lo = mu + s * pq.r1_e1_k05
    e1_hi = mu + s * pq.r1_e1_k95
    e2_lo = mu + s * pq.r1_e2_q05
    e2_hi = mu + s * pq.r1_e2_q95
    return IntervalResult(
        method="R1",
        e1_lower90=float(e1_lo),
        e1_upper90=float(e1_hi),
        e1_upper95=float(e1_hi),
        e2_lower90=float(e2_lo),
        e2_upper90=float(e2_hi),
        e2_upper95=float(e2_hi),
        e2_label="PI",
    )


def interval_r2_naive_ols(j_fit: JonesFit, n: int) -> IntervalResult:
    """R2: Naive OLS calibration band from Jones's top-k regression."""
    x0 = j_fit.forecast_psi(n)
    if j_fit.degenerate or j_fit.a >= 0.0 or j_fit.s_xx <= 1e-24:
        return IntervalResult(
            method="R2",
            e1_lower90=x0,
            e1_upper90=x0,
            e1_upper95=x0,
            e2_lower90=x0,
            e2_upper90=x0,
            e2_upper95=x0,
            e2_label="PI",
        )
    t_crit = float(stats.t.ppf(0.95, df=j_fit.k - 2))
    lev = ((x0 - j_fit.x_bar) ** 2) / j_fit.s_xx
    scale = j_fit.s_e / abs(j_fit.a)
    half_ci = t_crit * scale * math.sqrt(1.0 / float(j_fit.k) + lev)
    half_pi = t_crit * scale * math.sqrt(1.0 + 1.0 / float(j_fit.k) + lev)
    return IntervalResult(
        method="R2",
        e1_lower90=float(x0 - half_ci),
        e1_upper90=float(x0 + half_ci),
        e1_upper95=float(x0 + half_ci),
        e2_lower90=float(x0 - half_pi),
        e2_upper90=float(x0 + half_pi),
        e2_upper95=float(x0 + half_pi),
        e2_label="PI",
    )


def compute_all_intervals(
    scores: ArrayLike,
    n: int,
    pivot_cache: PivotCache,
    k: int = 10,
    n_boot: int = 2000,
    n_bayes: int = 4000,
    i7_grid_size: int = 400,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, float], dict[str, IntervalResult]]:
    """Compute all 4 point forecasters and all 9 interval methods on one evaluation sample."""
    arr = np.asarray(scores, dtype=np.float64)
    m = len(arr)
    if rng is None:
        rng = np.random.default_rng()

    pq = pivot_cache.get(k=k, m=m, n=n)

    j_fit = jones_fit(arr, k=k)
    ln_fit = lognormal_fit(arr)
    e_fit = exp_pot_fit(arr, k=k)
    g_fit = gpd_pot_fit(arr)

    points = {
        "jones": j_fit.forecast_psi(n),
        "lognormal_emax": ln_fit.forecast_psi_emax(n),
        "lognormal_quantile": ln_fit.forecast_psi_quantile(n),
        "exp_pot": e_fit.forecast_psi(n),
        "gpd_pot": g_fit.forecast_psi(n),
    }

    intervals = {
        "I1": interval_i1_bootstrap(arr, n=n, k=k, n_boot=n_boot, rng=rng),
        "I2": interval_i2_pivot_jones(j_fit, e_fit, pq, n=n),
        "I3": interval_i3_exp_pivot(e_fit, pq),
        "I4": interval_i4_exp_profile(e_fit, n=n),
        "I5": interval_i5_gpd_profile(g_fit, n=n),
        "I6": interval_i6_bayes_exp(e_fit, n=n, n_draws=n_bayes, rng=rng),
        "I7": interval_i7_bayes_gpd(
            arr, n=n, grid_size=i7_grid_size, n_samples=n_bayes, rng=rng, g_fit=g_fit
        ),
        "R1": interval_r1_lognormal(ln_fit, pq),
        "R2": interval_r2_naive_ols(j_fit, n=n),
    }
    return points, intervals
