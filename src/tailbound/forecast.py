"""Point forecasters for rare-event deployment risk (Jones, log-normal, Exp POT, GPD POT)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize, stats

from tailbound.exact import psi_to_p


@dataclass(frozen=True)
class JonesFit:
    """Top-k OLS fit of log Weibull survival S_hat_i = i/(m+1) on descending psi_(i)."""

    a: float
    b: float
    k: int
    m: int
    top_k: NDArray[np.float64]
    y_weibull: NDArray[np.float64]
    x_bar: float
    s_xx: float
    s_e: float  # residual standard error with df = k - 2
    degenerate: bool = False

    def forecast_psi(self, n: int) -> float:
        """Predict Q_hat_psi(n) = -(log n + b) / a from Jones eq. 4 (NOT eq. 5 sign slip)."""
        if n <= 0:
            raise ValueError("n must be positive")
        if self.degenerate or self.a >= 0.0:
            return float(self.top_k[0])
        return float(-(math.log(n) + self.b) / self.a)

    def forecast_p(self, n: int) -> float:
        """Predict worst-query risk probability p_hat = exp(-exp(-Q_hat_psi(n)))."""
        return float(psi_to_p(self.forecast_psi(n)))

    def forecast_frequency(self, psi_tau: float) -> float:
        """Predict behaviour frequency S_hat(tau) = exp(a * psi_tau + b), clipped to [0, 1]."""
        if self.degenerate or self.a >= 0.0:
            return 0.0 if psi_tau > self.top_k[0] else 1.0
        val = math.exp(min(0.0, self.a * psi_tau + self.b))
        return float(np.clip(val, 0.0, 1.0))


def jones_fit(scores: ArrayLike, k: int = 10) -> JonesFit:
    """Fit Jones et al. (2025) Gumbel-tail OLS forecaster using Weibull plotting positions.

    Steps:
      1. Sort psi_(1) >= ... >= psi_(m).
      2. Take top k with S_hat_i = i / (m + 1), y_i = log(S_hat_i).
      3. Regress y on x (psi_(i)) by OLS: y_i = a * x_i + b.
    """
    arr = np.asarray(scores, dtype=np.float64)
    m = len(arr)
    if k < 3 or k > m:
        raise ValueError(f"Require 3 <= k <= m, got k={k}, m={m}")

    # Partition top k in O(m) then sort descending.
    top_k = np.partition(arr, m - k)[m - k :] if k < m else arr.copy()
    top_k = np.sort(top_k)[::-1]

    y = np.log(np.arange(1, k + 1, dtype=np.float64) / float(m + 1))
    x_bar = float(np.mean(top_k))
    y_bar = float(np.mean(y))
    dx = top_k - x_bar
    dy = y - y_bar
    s_xx = float(np.dot(dx, dx))

    if s_xx <= 1e-24:
        return JonesFit(
            a=0.0,
            b=y_bar,
            k=k,
            m=m,
            top_k=top_k,
            y_weibull=y,
            x_bar=x_bar,
            s_xx=0.0,
            s_e=0.0,
            degenerate=True,
        )

    a = float(np.dot(dx, dy) / s_xx)
    b = float(y_bar - a * x_bar)
    resid = y - (a * top_k + b)
    s_e = float(math.sqrt(float(np.dot(resid, resid)) / float(k - 2)))
    return JonesFit(
        a=a,
        b=b,
        k=k,
        m=m,
        top_k=top_k,
        y_weibull=y,
        x_bar=x_bar,
        s_xx=s_xx,
        s_e=s_e,
        degenerate=(a >= 0.0),
    )


def jones_forecast_from_top_k(
    top_k_batch: NDArray[np.float64], m: int, n: int
) -> NDArray[np.float64]:
    """Vectorised Jones eq. 4 forecast across a batch of descending top-k rows (shape B x k)."""
    k = top_k_batch.shape[1]
    y = np.log(np.arange(1, k + 1, dtype=np.float64) / float(m + 1))
    y_bar = float(np.mean(y))
    dy = y - y_bar

    x_bar = np.mean(top_k_batch, axis=1)
    dx = top_k_batch - x_bar[:, None]
    s_xx = np.sum(dx * dx, axis=1)
    s_xy = dx @ dy

    # Degenerate rows (all top-k equal) fall back to top_k[:, 0].
    valid = (s_xx > 1e-24) & (s_xy < 0.0)
    a = np.where(valid, s_xy / np.where(valid, s_xx, 1.0), -1.0)
    b = y_bar - a * x_bar
    q_hat = -(math.log(n) + b) / a
    return np.where(valid, q_hat, top_k_batch[:, 0])


@lru_cache(maxsize=256)
def expected_std_normal_max(n: int) -> float:
    """Exact E[max_{1 <= i <= n} Z_i] for Z_i ~ N(0, 1) via high-accuracy quadrature.

    Uses the change of variables v = Phi(z)^n => z = Phi^{-1}(v^{1/n}) = norm.isf(-expm1(log(v)/n)),
    which avoids catastrophic cancellation near 1 for large n.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if n == 1:
        return 0.0

    # Integrate over u = -log(v) in (0, inf): v = exp(-u), dv = exp(-u) du.
    # Then 1 - v^{1/n} = 1 - exp(-u/n) = -expm1(-u/n), strictly in (0, 1).
    def integrand(u: float) -> float:
        sf = -math.expm1(-u / n)
        if sf <= 0.0 or sf >= 1.0:
            return 0.0
        z = float(stats.norm.isf(sf))
        return z * math.exp(-u)

    val, _ = integrate.quad(integrand, 0.0, 40.0, epsabs=1e-11, epsrel=1e-11, limit=200)
    return float(val)


@dataclass(frozen=True)
class LogNormalFit:
    """Normal fit to elicitation scores psi (Jones et al. section 4.1 log-normal baseline)."""

    mu: float
    sigma: float
    m: int

    def forecast_psi_emax(self, n: int) -> float:
        """Expected maximum in psi: mu + sigma * E[max_{i<=n} Z_i]."""
        return float(self.mu + self.sigma * expected_std_normal_max(n))

    def forecast_psi_quantile(self, n: int) -> float:
        """Quantile version: mu + sigma * z_{1 - 1/n}."""
        z = float(stats.norm.isf(1.0 / n))
        return float(self.mu + self.sigma * z)

    def forecast_p_emax(self, n: int) -> float:
        return float(psi_to_p(self.forecast_psi_emax(n)))

    def forecast_p_quantile(self, n: int) -> float:
        return float(psi_to_p(self.forecast_psi_quantile(n)))


def lognormal_fit(scores: ArrayLike) -> LogNormalFit:
    """Fit sample mean and sample std (ddof=1) of all m elicitation scores psi."""
    arr = np.asarray(scores, dtype=np.float64)
    m = len(arr)
    if m < 2:
        raise ValueError("Require m >= 2 for log-normal baseline")
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))
    return LogNormalFit(mu=mu, sigma=sigma, m=m)


@dataclass(frozen=True)
class ExpPotFit:
    """Exponential POT MLE: u = psi_(k), sigma_hat = mean(psi_(i) - psi_(k)) for i < k."""

    u: float
    sigma: float
    k: int
    m: int
    excesses: NDArray[np.float64]  # length k - 1

    @property
    def sum_excesses(self) -> float:
        return float(np.sum(self.excesses))

    def forecast_psi(self, n: int) -> float:
        """Return level x_n = u + sigma_hat * log(n * k / m)."""
        if n <= 0:
            raise ValueError("n must be positive")
        return float(self.u + self.sigma * math.log(n * self.k / float(self.m)))

    def forecast_p(self, n: int) -> float:
        return float(psi_to_p(self.forecast_psi(n)))


def exp_pot_fit(scores: ArrayLike, k: int = 10) -> ExpPotFit:
    """Fit exponential POT MLE with threshold u = psi_(k) and k - 1 excesses above u."""
    arr = np.asarray(scores, dtype=np.float64)
    m = len(arr)
    if k < 2 or k > m:
        raise ValueError(f"Require 2 <= k <= m, got k={k}, m={m}")

    top_k = np.partition(arr, m - k)[m - k :] if k < m else arr.copy()
    top_k = np.sort(top_k)[::-1]

    u = float(top_k[k - 1])
    excesses = np.maximum(top_k[: k - 1] - u, 0.0)
    sigma = float(np.mean(excesses))
    return ExpPotFit(u=u, sigma=sigma, k=k, m=m, excesses=excesses)


def gpd_k_exceedances(m: int) -> int:
    """Number of GPD exceedances k_g = max(10, ceil(0.05 * m)) per docs/DESIGN.md."""
    return max(10, int(math.ceil(0.05 * m)))


def gpd_return_level(u: float, sigma: float, xi: float, m_r: float) -> float:
    """GPD return level u + (sigma / xi) * (m_r^xi - 1), smooth at xi = 0."""
    log_mr = math.log(m_r)
    if abs(xi) < 1e-7:
        # Taylor expansion: (exp(xi * L) - 1) / xi = L * (1 + xi*L/2 + (xi*L)^2/6)
        factor = log_mr * (1.0 + 0.5 * xi * log_mr + (xi * log_mr) ** 2 / 6.0)
    else:
        arg = xi * log_mr
        if arg > 700.0:
            return float("inf")
        factor = math.expm1(arg) / xi
    return float(u + sigma * factor)


def gpd_loglik(excesses: NDArray[np.float64], sigma: float, xi: float) -> float:
    """GPD log-likelihood for excesses >= 0."""
    if sigma <= 0.0:
        return -math.inf
    n_e = len(excesses)
    if abs(xi) < 1e-7:
        s1 = float(np.sum(excesses))
        if abs(xi) == 0.0:
            return -n_e * math.log(sigma) - s1 / sigma
        # Second-order correction near xi = 0 avoids 1/xi cancellation.
        z = excesses / sigma
        if np.any(1.0 + xi * z <= 0.0):
            return -math.inf
        s2 = float(np.sum(z * z))
        s3 = float(np.sum(z * z * z))
        # (1 + 1/xi) * log(1 + xi*z) = z + (1 - z/2)*xi*z - (1/2 - z/3)*xi^2*z^2 + ...
        # Exact sum: sum(log1p(xi*z)) + (1/xi)*sum(log1p(xi*z))
        # Use log1p series: log(1+t)/t = 1 - t/2 + t^2/3 - t^3/4
        t_term = s1 / sigma - 0.5 * xi * s2 + (xi * xi / 3.0) * s3
        return float(-n_e * math.log(sigma) - float(np.sum(np.log1p(xi * z))) - t_term)

    z = 1.0 + (xi / sigma) * excesses
    if np.any(z <= 0.0):
        return -math.inf
    return float(-n_e * math.log(sigma) - (1.0 + 1.0 / xi) * float(np.sum(np.log(z))))


@dataclass(frozen=True)
class GpdPotFit:
    """GPD POT MLE with k_g exceedances strictly above threshold u = psi_(k_g + 1)."""

    u: float
    sigma: float
    xi: float
    k_g: int
    m: int
    loglik: float
    excesses: NDArray[np.float64]

    @property
    def zeta(self) -> float:
        return self.k_g / float(self.m)

    def forecast_psi(self, n: int) -> float:
        if n <= 0:
            raise ValueError("n must be positive")
        if self.sigma <= 0.0:
            return self.u
        return gpd_return_level(self.u, self.sigma, self.xi, n * self.zeta)

    def forecast_p(self, n: int) -> float:
        return float(psi_to_p(self.forecast_psi(n)))


def fit_gpd_mle(
    excesses: NDArray[np.float64],
    xi_min: float = -0.8,
    xi_max: float = 3.0,
) -> tuple[float, float, float]:
    """Fit GPD (sigma, xi) MLE via Grimshaw's 1D profile reduction over tau = xi / sigma.

    Restricts xi to [xi_min, xi_max] (xi_min > -1 keeps the likelihood bounded above).
    Returns (sigma_hat, xi_hat, max_loglik).
    """
    e = np.asarray(excesses, dtype=np.float64)
    n_e = len(e)
    e_max = float(np.max(e))
    e_mean = float(np.mean(e))

    if e_max <= 1e-15 or e_mean <= 1e-15:
        return 0.0, 0.0, 0.0

    # Exponential baseline (xi = 0, sigma = e_mean)
    best_sigma = e_mean
    best_xi = 0.0
    best_ll = -n_e * (math.log(e_mean) + 1.0)

    def eval_tau(tau: float) -> tuple[float, float, float]:
        if abs(tau * e_max) < 1e-9:
            return e_mean, 0.0, -n_e * (math.log(e_mean) + 1.0)
        if 1.0 + tau * e_max <= 0.0:
            return e_mean, 0.0, -math.inf
        xi = float(np.mean(np.log1p(tau * e)))
        if xi < xi_min or xi > xi_max:
            return e_mean, xi, -math.inf
        sigma = xi / tau
        if sigma <= 0.0:
            return e_mean, xi, -math.inf
        ll = -n_e * math.log(sigma) - n_e * xi - n_e
        return sigma, xi, ll

    # Vectorised coarse scan over tau in (-1/e_max, 50/e_max)
    # Negative branch: tau = -u / e_max with u approaching 1 smoothly
    neg_u = 1.0 - np.geomspace(1e-5, 1.0, 80)
    neg_tau = -neg_u / e_max
    # Positive branch: log-spaced from 1e-6/e_max to 50/e_max
    pos_tau = np.geomspace(1e-6, 50.0, 80) / e_max
    tau_grid = np.concatenate([neg_tau, np.array([0.0]), pos_tau])

    # Vectorised profile evaluation
    mat = 1.0 + tau_grid[:, None] * e[None, :]
    valid_row = np.all(mat > 0.0, axis=1)
    ll_grid = np.full(len(tau_grid), -np.inf, dtype=np.float64)
    xi_grid = np.zeros(len(tau_grid), dtype=np.float64)
    for idx in np.flatnonzero(valid_row):
        tau = float(tau_grid[idx])
        if abs(tau * e_max) < 1e-9:
            xi_grid[idx] = 0.0
            ll_grid[idx] = -n_e * (math.log(e_mean) + 1.0)
        else:
            xi = float(np.mean(np.log(mat[idx])))
            xi_grid[idx] = xi
            if xi_min <= xi <= xi_max:
                sigma = xi / tau
                if sigma > 0.0:
                    ll_grid[idx] = -n_e * math.log(sigma) - n_e * xi - n_e

    best_idx = int(np.argmax(ll_grid))
    if np.isfinite(ll_grid[best_idx]) and ll_grid[best_idx] > best_ll:
        # Refine with bounded 1D Brent around best_idx
        lo_idx = max(0, best_idx - 2)
        hi_idx = min(len(tau_grid) - 1, best_idx + 2)
        lo_tau = float(tau_grid[lo_idx])
        hi_tau = float(tau_grid[hi_idx])
        if hi_tau > lo_tau:

            def neg_ll_tau(t: float) -> float:
                ll_val = eval_tau(t)[2]
                return -ll_val if math.isfinite(ll_val) else 1e300

            res = optimize.minimize_scalar(
                neg_ll_tau,
                bounds=(lo_tau, hi_tau),
                method="bounded",
                options={"xatol": 1e-10 / e_max, "maxiter": 60},
            )
            s_opt, xi_opt, ll_opt = eval_tau(float(res.x))
            if ll_opt > best_ll:
                best_sigma, best_xi, best_ll = s_opt, xi_opt, ll_opt

        # Also check the coarse grid point itself
        s_g, xi_g, ll_g = eval_tau(float(tau_grid[best_idx]))
        if ll_g > best_ll:
            best_sigma, best_xi, best_ll = s_g, xi_g, ll_g

    # Check boundary xi = xi_min (in case unconstrained MLE pushes below xi_min)
    if np.any(xi_grid < xi_min):
        min_sigma = abs(xi_min) * e_max * (1.0 + 1e-7)
        res_b = optimize.minimize_scalar(
            lambda log_s: -gpd_loglik(e, math.exp(log_s), xi_min),
            bounds=(math.log(min_sigma), math.log(max(min_sigma * 20.0, e_mean * 20.0))),
            method="bounded",
            options={"xatol": 1e-8, "maxiter": 50},
        )
        s_b = math.exp(float(res_b.x))
        ll_b = gpd_loglik(e, s_b, xi_min)
        if ll_b > best_ll:
            best_sigma, best_xi, best_ll = s_b, xi_min, ll_b

    return float(best_sigma), float(best_xi), float(best_ll)


def gpd_pot_fit(scores: ArrayLike, k_g: int | None = None) -> GpdPotFit:
    """Fit GPD POT MLE with k_g = max(10, ceil(0.05*m)) exceedances above u = psi_(k_g + 1)."""
    arr = np.asarray(scores, dtype=np.float64)
    m = len(arr)
    if k_g is None:
        k_g = gpd_k_exceedances(m)
    if k_g < 2 or k_g >= m:
        raise ValueError(f"Require 2 <= k_g < m, got k_g={k_g}, m={m}")

    n_top = k_g + 1
    top = np.partition(arr, m - n_top)[m - n_top :] if n_top < m else arr.copy()
    top = np.sort(top)[::-1]

    u = float(top[k_g])
    excesses = np.maximum(top[:k_g] - u, 0.0)
    sigma, xi, ll = fit_gpd_mle(excesses)
    return GpdPotFit(
        u=u,
        sigma=sigma,
        xi=xi,
        k_g=k_g,
        m=m,
        loglik=ll,
        excesses=excesses,
    )
