"""Cached exact pivot distributions for I2 (Jones), I3 (Exp POT), and R1 (Log-normal)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import stats

DEFAULT_PIVOT_DRAWS = 1_000_000
DEFAULT_PIVOT_SEED = 20261121


@dataclass(frozen=True)
class PivotQuantiles:
    """Exact simulated pivot quantiles for one (k, m, n) triple."""

    k: int
    m: int
    n: int
    n_draws: int
    # I2: J = (Q_hat_J - target) / sigma_hat  =>  [Q_hat_J - sigma_hat*q95, Q_hat_J - sigma_hat*q05]
    i2_e1_q05: float
    i2_e1_q95: float
    i2_e2_q05: float
    i2_e2_q95: float
    # I3: T = (target - psi_(k)) / sigma_hat  =>  [psi_(k) + sigma_hat*q05, psi_(k) + sigma_hat*q95]
    i3_e1_q05: float
    i3_e1_q95: float
    i3_e2_q05: float
    i3_e2_q95: float
    # R1 E1: noncentral-t tolerance factors t_{m-1, sqrt(m)*z_{1-1/n}, q} / sqrt(m)
    r1_e1_k05: float
    r1_e1_k95: float
    # R1 E2: P_2 = (W_n - psi_bar) / s  =>  [psi_bar + s*q05, psi_bar + s*q95]
    r1_e2_q05: float
    r1_e2_q95: float


def normal_tolerance_factor(m: int, p: float, conf: float) -> float:
    """One-sided normal tolerance factor k_1 so P(mu + z_p * sigma <= xbar + k_1 * s) = conf.

    Equals t_{m-1, delta=sqrt(m)*z_p, conf} / sqrt(m). Uses scipy.stats.nct.ppf with a
    numerical fallback for extreme noncentrality parameters.
    """
    if m < 2:
        raise ValueError("m must be >= 2")
    df = m - 1
    z_p = float(stats.norm.ppf(p))
    nc = math.sqrt(m) * z_p
    q = float(stats.nct.ppf(conf, df=df, nc=nc))
    if not math.isfinite(q):
        # Fallback: direct high-precision Monte Carlo if nct.ppf overflows at extreme nc
        rng = np.random.default_rng(1234567 + m)
        z = rng.standard_normal(2_000_000)
        chi2 = rng.chisquare(df, size=2_000_000)
        t_draws = (nc + z) / np.sqrt(chi2 / df)
        q = float(np.quantile(t_draws, conf))
    return float(q / math.sqrt(m))


def simulate_exp_top_k_depths(
    k: int,
    m: int,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate top-k order statistics of m iid Exp(1) variables via exact Rényi representation.

    Returns:
      d_k: shape (n_draws,) — k-th largest depth E_(k) = -log(Beta(k, m - k + 1))
      top_k: shape (n_draws, k) — descending E_(1) >= ... >= E_(k)
    """
    # Exact law: E_(k) = -log(U_(k:m)) where U_(k:m) ~ Beta(k, m - k + 1).
    u_k = rng.beta(float(k), float(m - k + 1), size=n_draws)
    d_k = -np.log(np.maximum(u_k, np.finfo(np.float64).tiny))

    # Independent spacings: E_(i) - E_(i+1) = Z_i / i for i = 1..k-1.
    z = rng.standard_exponential(size=(n_draws, k - 1))
    divisors = np.arange(1, k, dtype=np.float64)
    spacings = z / divisors[None, :]  # spacing_i = E_(i) - E_(i+1), i=1..k-1

    # Cumulative sum from bottom (k-1 down to 1) gives E_(i) - E_(k).
    cum_above_k = np.cumsum(spacings[:, ::-1], axis=1)[:, ::-1]  # shape (n_draws, k - 1)
    top_k = np.empty((n_draws, k), dtype=np.float64)
    top_k[:, : k - 1] = d_k[:, None] + cum_above_k
    top_k[:, k - 1] = d_k
    return d_k, top_k


def simulate_exp_max(n: int, n_draws: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Simulate exact D^W = max_{1<=i<=n} E_i for E_i ~ Exp(1) via inversion."""
    u = rng.uniform(np.finfo(np.float64).tiny, 1.0, size=n_draws)
    # 1 - U^{1/n} = -expm1(log(U) / n)
    one_minus_u_root = -np.expm1(np.log(u) / float(n))
    return -np.log(np.maximum(one_minus_u_root, np.finfo(np.float64).tiny))


def simulate_normal_max(n: int, n_draws: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Simulate exact W_n = max_{1<=i<=n} Z_i for Z_i ~ N(0, 1) via inversion."""
    u = rng.uniform(np.finfo(np.float64).tiny, 1.0, size=n_draws)
    sf = -np.expm1(np.log(u) / float(n))
    return stats.norm.isf(np.clip(sf, np.finfo(np.float64).tiny, 1.0 - 1e-16))


def simulate_i3_t1(
    k: int, m: int, n: int, n_draws: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Exact Rényi law for I3 pivot T_1 = (log n - D_(k)) * (k - 1) / G."""
    u_k = rng.beta(float(k), float(m - k + 1), size=n_draws)
    d_k = -np.log(np.maximum(u_k, np.finfo(np.float64).tiny))
    g = rng.gamma(shape=float(k - 1), scale=1.0, size=n_draws)
    return (math.log(n) - d_k) * float(k - 1) / g


def compute_pivot_quantiles(
    k: int,
    m: int,
    n: int,
    n_draws: int = DEFAULT_PIVOT_DRAWS,
    seed: int = DEFAULT_PIVOT_SEED,
) -> PivotQuantiles:
    """Compute exact pivot quantiles for I2, I3, and R1 at (k, m, n)."""
    # Derive deterministic per-triple seed so cache order never affects values.
    triple_seed = (seed * 1_000_003 ^ (k * 97 + m * 10_007 + n * 1_000_033)) & 0xFFFFFFFF
    rng = np.random.default_rng(triple_seed)

    # Simulate in chunks of 200,000 to keep peak RAM modest (< 50 MB).
    chunk_size = min(n_draws, 200_000)
    j_e1_parts: list[NDArray[np.float64]] = []
    j_e2_parts: list[NDArray[np.float64]] = []
    t_e1_parts: list[NDArray[np.float64]] = []
    t_e2_parts: list[NDArray[np.float64]] = []
    r1_e2_parts: list[NDArray[np.float64]] = []

    y = np.log(np.arange(1, k + 1, dtype=np.float64) / float(m + 1))
    y_bar = float(np.mean(y))
    dy = y - y_bar
    log_n = math.log(n)

    remaining = n_draws
    while remaining > 0:
        c = min(chunk_size, remaining)
        remaining -= c

        d_k, top_k = simulate_exp_top_k_depths(k, m, c, rng)
        d_w = simulate_exp_max(n, c, rng)

        # Exp POT scale estimator sigma_hat = mean(E_(i) - E_(k)), i < k
        sigma_hat = np.mean(top_k[:, : k - 1] - d_k[:, None], axis=1)

        # Jones forecast Q_hat_J on top_k
        x_bar = np.mean(top_k, axis=1)
        dx = top_k - x_bar[:, None]
        s_xx = np.sum(dx * dx, axis=1)
        s_xy = dx @ dy
        a = s_xy / s_xx
        b = y_bar - a * x_bar
        q_hat_j = -(log_n + b) / a

        # I2 pivots: J = (Q_hat_J - target) / sigma_hat
        j_e1_parts.append((q_hat_j - log_n) / sigma_hat)
        j_e2_parts.append((q_hat_j - d_w) / sigma_hat)

        # I3 pivots: T = (target - D_(k)) / sigma_hat
        t_e1_parts.append((log_n - d_k) / sigma_hat)
        t_e2_parts.append((d_w - d_k) / sigma_hat)

        # R1 E2 pivot: P_2 = (W_n - Z_bar) / s
        w_norm = simulate_normal_max(n, c, rng)
        z_bar = rng.standard_normal(size=c) / math.sqrt(m)
        s_norm = np.sqrt(rng.chisquare(df=m - 1, size=c) / float(m - 1))
        r1_e2_parts.append((w_norm - z_bar) / s_norm)

    j_e1 = np.concatenate(j_e1_parts)
    j_e2 = np.concatenate(j_e2_parts)
    t_e1 = np.concatenate(t_e1_parts)
    t_e2 = np.concatenate(t_e2_parts)
    r1_e2 = np.concatenate(r1_e2_parts)

    i2_e1_q05, i2_e1_q95 = np.quantile(j_e1, [0.05, 0.95])
    i2_e2_q05, i2_e2_q95 = np.quantile(j_e2, [0.05, 0.95])
    i3_e1_q05, i3_e1_q95 = np.quantile(t_e1, [0.05, 0.95])
    i3_e2_q05, i3_e2_q95 = np.quantile(t_e2, [0.05, 0.95])
    r1_e2_q05, r1_e2_q95 = np.quantile(r1_e2, [0.05, 0.95])

    p_q = 1.0 - 1.0 / float(n)
    r1_e1_k05 = normal_tolerance_factor(m, p_q, 0.05)
    r1_e1_k95 = normal_tolerance_factor(m, p_q, 0.95)

    return PivotQuantiles(
        k=k,
        m=m,
        n=n,
        n_draws=n_draws,
        i2_e1_q05=float(i2_e1_q05),
        i2_e1_q95=float(i2_e1_q95),
        i2_e2_q05=float(i2_e2_q05),
        i2_e2_q95=float(i2_e2_q95),
        i3_e1_q05=float(i3_e1_q05),
        i3_e1_q95=float(i3_e1_q95),
        i3_e2_q05=float(i3_e2_q05),
        i3_e2_q95=float(i3_e2_q95),
        r1_e1_k05=float(r1_e1_k05),
        r1_e1_k95=float(r1_e1_k95),
        r1_e2_q05=float(r1_e2_q05),
        r1_e2_q95=float(r1_e2_q95),
    )


class PivotCache:
    """In-memory and optional disk-backed JSON cache of PivotQuantiles per (k, m, n)."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        n_draws: int = DEFAULT_PIVOT_DRAWS,
        seed: int = DEFAULT_PIVOT_SEED,
    ) -> None:
        self.cache_dir = cache_dir
        self.n_draws = n_draws
        self.seed = seed
        self._mem: dict[tuple[int, int, int], PivotQuantiles] = {}

    def get(self, k: int, m: int, n: int) -> PivotQuantiles:
        key = (k, m, n)
        if key in self._mem:
            return self._mem[key]

        if self.cache_dir is not None:
            path = self.cache_dir / f"pivot_k{k}_m{m}_n{n}_d{self.n_draws}_s{self.seed}.json"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                pq = PivotQuantiles(**data)
                self._mem[key] = pq
                return pq

        pq = compute_pivot_quantiles(k, m, n, n_draws=self.n_draws, seed=self.seed)
        self._mem[key] = pq
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"pivot_k{k}_m{m}_n{n}_d{self.n_draws}_s{self.seed}.json"
            path.write_text(json.dumps(pq.__dict__, indent=2), encoding="utf-8")
        return pq
