"""Synthetic populations with known tails (P = 2e6) for offline coverage verification."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

DEFAULT_SYNTHETIC_POOL_SIZE = 2_000_000
DEFAULT_SYNTHETIC_SEED = 20261121

SYNTHETIC_POPULATIONS = (
    "exp",
    "normal",
    "mixture_occupancy",
    "beta_bounded",
)


def generate_synthetic_pool(
    name: str,
    pool_size: int = DEFAULT_SYNTHETIC_POOL_SIZE,
    seed: int = DEFAULT_SYNTHETIC_SEED,
) -> NDArray[np.float64]:
    """Generate a sorted 1D pool of elicitation scores psi for one of four populations.

    Populations (per docs/DESIGN.md section 6):
      - exp: psi ~ Exp(1) - 5.0 (location-shifted so p = exp(-exp(-psi)) is realistic;
             location shifts cancel in all location-scale-invariant EVT methods!)
      - normal: psi ~ Normal(-3.0, 1.0^2)
      - mixture_occupancy: 99.85% Exp(1) bulk + 0.15% shifted Exp(1) rare component (+10.0 shift),
                           modeling Schwarzer & Niekum Fig. 3a occupancy under-coverage
                           (shift 10.0 > -log(0.0015) = 6.50 so the rare tail dominates at large n)
      - beta_bounded: psi ~ -4.0 + 4.0 * Beta(2, 2), bounded upper tail (reverse occupancy)
    """
    pop_offsets = {
        "exp": 11,
        "normal": 23,
        "mixture_occupancy": 37,
        "beta_bounded": 53,
    }
    if name not in pop_offsets:
        raise ValueError(f"Unknown synthetic population: {name!r}")

    rng = np.random.default_rng(seed + pop_offsets[name])

    if name == "exp":
        # Shift by -5.0 so p = exp(-exp(-psi)) spans realistic rare-event probabilities
        # while preserving exact exponential tail shape (all EVT methods are location-invariant).
        psi = rng.standard_exponential(size=pool_size) - 5.0
    elif name == "normal":
        psi = rng.normal(loc=-3.0, scale=1.0, size=pool_size)
    elif name == "mixture_occupancy":
        # 99.85% Exp(1) bulk + 0.15% rare shifted-Exp(1) component (+10.0 shift)
        psi = rng.standard_exponential(size=pool_size) - 5.0
        rare = rng.random(size=pool_size) < 0.0015
        psi[rare] += 10.0
    elif name == "beta_bounded":
        # Bounded upper endpoint at 0.0 with Beta(2, 2) shape (true GPD xi = -0.5)
        psi = -4.0 + 4.0 * rng.beta(2.0, 2.0, size=pool_size)
    else:
        raise ValueError(f"Unknown synthetic population: {name!r}")

    psi.sort()
    return psi
