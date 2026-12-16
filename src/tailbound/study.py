"""Checkpointed coverage study engine for synthetic and real scored pools."""

from __future__ import annotations

import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from tailbound.exact import (
    exact_interval_coverage,
    exact_pool_quantile,
    pool_cdf,
    pool_cdf_left,
    pool_hit_max_prob,
    psi_to_log10p,
    rank_exceedance_prob_finite,
)
from tailbound.intervals import METHOD_ORDER, compute_all_intervals
from tailbound.pivots import DEFAULT_PIVOT_DRAWS, PivotCache, PivotQuantiles

DEFAULT_REPS = 2000
DEFAULT_K = 10
DEFAULT_M_GRID = (100, 300, 1000)
DEFAULT_N_GRID = (10_000, 30_000, 50_000)


def coverage_verdict(cov: float, se: float, nominal: float) -> str:
    """Fixed wording from docs/DESIGN.md section 6.

    - 'covers': 95% MC interval includes nominal or lies above it (cov + 1.96*se >= nominal)
    - 'under-covers': upper end is below nominal - 2 pp (cov + 1.96*se < nominal - 0.02)
    - 'inconclusive': otherwise
    """
    ci_hi = cov + 1.96 * se
    if ci_hi >= nominal:
        return "covers"
    if ci_hi < nominal - 0.02:
        return "under-covers"
    return "inconclusive"


@dataclass(frozen=True)
class CellMethodRow:
    """One output row in study.csv / synthetic_study.csv: one (population/target, m, n, method)."""

    dataset: str
    target: str
    pool_size: int
    m: int
    n: int
    n_over_p: float
    hit_max_prob: float
    rank_null_prob: float
    reps: int
    method: str
    e2_label: str
    # Primary: one-sided 95% upper PI for W_n (E2)
    e2_u95_cov: float
    e2_u95_se: float
    e2_u95_ci_lo: float
    e2_u95_ci_hi: float
    e2_u95_verdict: str
    e2_u95_c_q10: float
    e2_u95_c_q25: float
    e2_u95_c_q50: float
    e2_u95_c_q90: float
    # Secondary: two-sided 90% PI for W_n (E2)
    e2_90_cov: float
    e2_90_se: float
    e2_90_miss_below: float
    e2_90_miss_above: float
    e2_90_verdict: str
    # Secondary: one-sided 95% upper CI for Q(n) (E1)
    e1_u95_cov: float
    e1_u95_se: float
    e1_u95_verdict: str
    # Secondary: two-sided 90% CI for Q(n) (E1)
    e1_90_cov: float
    e1_90_se: float
    e1_90_miss_below: float
    e1_90_miss_above: float
    e1_90_verdict: str
    # Width & point forecast diagnostics
    median_log10p_width_e1: float
    median_log10p_width_e2: float
    median_psi_width_e1: float
    median_psi_width_e2: float
    # Point forecast diagnostics (associated with each method's forecaster family)
    point_forecaster: str
    point_bias_log10p_q: float
    point_mae_log10p_w: float
    point_within_1oom_w: float
    point_underest_rate_w: float
    true_q_psi: float
    true_q_log10p: float


_METHOD_TO_POINT = {
    "I1": "jones",
    "I2": "jones",
    "I3": "exp_pot",
    "I4": "exp_pot",
    "I5": "gpd_pot",
    "I6": "exp_pot",
    "I7": "gpd_pot",
    "R1": "lognormal_emax",
    "R2": "jones",
}


class _BatchResult(TypedDict):
    points: dict[str, NDArray[np.float64]]
    intervals: dict[str, dict[str, NDArray[np.float64]]]
    w_realised: dict[str, NDArray[np.float64]]


def _eval_batch_worker(
    sorted_pool: NDArray[np.float64],
    m: int,
    n: int,
    reps: int,
    seed: int,
    k: int,
    pq: PivotQuantiles,
    n_boot: int,
    n_bayes: int,
    i7_grid_size: int,
) -> _BatchResult:
    """Run `reps` independent evaluation draws on one worker process."""
    p_size = len(sorted_pool)
    rng = np.random.default_rng(seed)

    # Local in-memory cache pre-populated with pq so workers never recompute pivots
    cache = PivotCache(cache_dir=None, n_draws=pq.n_draws)
    cache._mem[(k, m, n)] = pq

    point_names = ("jones", "lognormal_emax", "lognormal_quantile", "exp_pot", "gpd_pot")
    pt_preds = {name: np.empty(reps, dtype=np.float64) for name in point_names}
    iv_arrays: dict[str, dict[str, NDArray[np.float64]]] = {
        meth: {
            "e1_lo": np.empty(reps, dtype=np.float64),
            "e1_hi": np.empty(reps, dtype=np.float64),
            "e1_u95": np.empty(reps, dtype=np.float64),
            "e2_lo": np.empty(reps, dtype=np.float64),
            "e2_hi": np.empty(reps, dtype=np.float64),
            "e2_u95": np.empty(reps, dtype=np.float64),
        }
        for meth in METHOD_ORDER
    }

    # Draw one independent deployment max W_n per rep ONLY for point-forecast sanity metrics
    # (1-OOM share, MAE log10 p, under-est rate — never used for E2 interval coverage!).
    u_dep = rng.uniform(np.finfo(np.float64).tiny, 1.0, size=reps)
    # Exact inverse CDF of F^n: F(W_n) >= U^{1/n}
    u_root = np.exp(np.log(u_dep) / float(n))
    w_idx = np.minimum(p_size - 1, np.floor(u_root * p_size).astype(np.int64))
    w_realised = sorted_pool[w_idx]

    for r in range(reps):
        idx = rng.integers(0, p_size, size=m)
        sample = sorted_pool[idx]
        pts, ivs = compute_all_intervals(
            sample,
            n=n,
            pivot_cache=cache,
            k=k,
            n_boot=n_boot,
            n_bayes=n_bayes,
            i7_grid_size=i7_grid_size,
            rng=rng,
        )
        for pname in point_names:
            pt_preds[pname][r] = pts[pname]
        for meth in METHOD_ORDER:
            res = ivs[meth]
            iv_arrays[meth]["e1_lo"][r] = res.e1_lower90
            iv_arrays[meth]["e1_hi"][r] = res.e1_upper90
            iv_arrays[meth]["e1_u95"][r] = res.e1_upper95
            iv_arrays[meth]["e2_lo"][r] = res.e2_lower90
            iv_arrays[meth]["e2_hi"][r] = res.e2_upper90
            iv_arrays[meth]["e2_u95"][r] = res.e2_upper95

    return {"points": pt_preds, "intervals": iv_arrays, "w_realised": {"w": w_realised}}


def run_cell(
    sorted_pool: NDArray[np.float64],
    dataset: str,
    target: str,
    m: int,
    n: int,
    pivot_cache: PivotCache,
    reps: int = DEFAULT_REPS,
    k: int = DEFAULT_K,
    seed: int = 20261121,
    n_boot: int = 2000,
    n_bayes: int = 4000,
    i7_grid_size: int = 400,
    workers: int = 1,
) -> list[CellMethodRow]:
    """Run one (dataset, target, m, n) cell across R evaluation draws and return 9 method rows."""
    p_size = len(sorted_pool)
    pq = pivot_cache.get(k=k, m=m, n=n)
    q_true_psi = exact_pool_quantile(sorted_pool, n)
    q_true_log10p = float(psi_to_log10p(q_true_psi))
    hit_max = pool_hit_max_prob(p_size, n)
    rank_null = rank_exceedance_prob_finite(sorted_pool, m, n)

    # Split reps deterministically across workers
    n_workers = max(1, min(workers, reps))
    base_reps = reps // n_workers
    rem = reps % n_workers
    chunks = [base_reps + (1 if i < rem else 0) for i in range(n_workers)]

    cell_seed = (
        seed ^ (hash((dataset, target)) & 0xFFFFFFFF) ^ (m * 10_007 + n * 1_000_033)
    ) & 0xFFFFFFFF

    results_parts: list[_BatchResult] = []
    if n_workers == 1:
        results_parts.append(
            _eval_batch_worker(
                sorted_pool, m, n, reps, cell_seed, k, pq, n_boot, n_bayes, i7_grid_size
            )
        )
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = []
            for wi, c_reps in enumerate(chunks):
                w_seed = (cell_seed + wi * 7_919) & 0xFFFFFFFF
                futs.append(
                    ex.submit(
                        _eval_batch_worker,
                        sorted_pool,
                        m,
                        n,
                        c_reps,
                        w_seed,
                        k,
                        pq,
                        n_boot,
                        n_bayes,
                        i7_grid_size,
                    )
                )
            for fut in as_completed(futs):
                results_parts.append(fut.result())

    # Merge worker chunks
    w_realised = np.concatenate([part["w_realised"]["w"] for part in results_parts])
    w_realised_log10p = np.asarray(psi_to_log10p(w_realised), dtype=np.float64)

    point_names = ("jones", "lognormal_emax", "lognormal_quantile", "exp_pot", "gpd_pot")
    pt_preds = {
        pn: np.concatenate([part["points"][pn] for part in results_parts]) for pn in point_names
    }

    e2_labels = {
        "I1": "CI used as PI",
        "I2": "PI",
        "I3": "PI",
        "I4": "CI used as PI",
        "I5": "CI used as PI",
        "I6": "predictive",
        "I7": "predictive",
        "R1": "PI",
        "R2": "PI",
    }

    rows: list[CellMethodRow] = []
    for meth in METHOD_ORDER:
        e1_lo = np.concatenate([p["intervals"][meth]["e1_lo"] for p in results_parts])
        e1_hi = np.concatenate([p["intervals"][meth]["e1_hi"] for p in results_parts])
        e1_u95 = np.concatenate([p["intervals"][meth]["e1_u95"] for p in results_parts])
        e2_lo = np.concatenate([p["intervals"][meth]["e2_lo"] for p in results_parts])
        e2_hi = np.concatenate([p["intervals"][meth]["e2_hi"] for p in results_parts])
        e2_u95 = np.concatenate([p["intervals"][meth]["e2_u95"] for p in results_parts])

        # Exact E2 conditional coverages c_r = F(U)^n - F(L-)^n (ZERO deployment simulation noise)
        c_u95 = np.asarray(
            exact_interval_coverage(sorted_pool, -np.inf, e2_u95, n), dtype=np.float64
        )
        c_90 = np.asarray(exact_interval_coverage(sorted_pool, e2_lo, e2_hi, n), dtype=np.float64)
        miss_below_e2 = np.power(np.asarray(pool_cdf_left(sorted_pool, e2_lo), dtype=np.float64), n)
        miss_above_e2 = 1.0 - np.power(
            np.asarray(pool_cdf(sorted_pool, e2_hi), dtype=np.float64), n
        )

        e2_u95_cov = float(np.mean(c_u95))
        e2_u95_se = float(np.std(c_u95, ddof=1) / math.sqrt(reps))
        e2_u95_q10, e2_u95_q25, e2_u95_q50, e2_u95_q90 = np.quantile(
            c_u95, [0.10, 0.25, 0.50, 0.90]
        )

        e2_90_cov = float(np.mean(c_90))
        e2_90_se = float(np.std(c_90, ddof=1) / math.sqrt(reps))

        # E1 indicator coverage for fixed pool quantile Q(n)
        hit_e1_u95 = (q_true_psi <= e1_u95).astype(np.float64)
        e1_u95_cov = float(np.mean(hit_e1_u95))
        e1_u95_se = float(math.sqrt(max(e1_u95_cov * (1.0 - e1_u95_cov), 0.0) / float(reps)))

        hit_e1_90 = ((e1_lo <= q_true_psi) & (q_true_psi <= e1_hi)).astype(np.float64)
        e1_90_cov = float(np.mean(hit_e1_90))
        e1_90_se = float(math.sqrt(max(e1_90_cov * (1.0 - e1_90_cov), 0.0) / float(reps)))
        e1_miss_below = float(np.mean(q_true_psi < e1_lo))
        e1_miss_above = float(np.mean(q_true_psi > e1_hi))

        # Widths in psi and log10(p) space
        w_psi_e1 = float(np.median(e1_hi - e1_lo))
        w_psi_e2 = float(np.median(e2_hi - e2_lo))
        l10_e1_hi = np.asarray(psi_to_log10p(e1_hi), dtype=np.float64)
        l10_e1_lo = np.asarray(psi_to_log10p(e1_lo), dtype=np.float64)
        l10_e2_hi = np.asarray(psi_to_log10p(e2_hi), dtype=np.float64)
        l10_e2_lo = np.asarray(psi_to_log10p(e2_lo), dtype=np.float64)
        # Filter finite log10 widths (if L is very negative, log10 p can underflow to -inf)
        diff_e1 = l10_e1_hi - l10_e1_lo
        diff_e2 = l10_e2_hi - l10_e2_lo
        w_l10_e1 = float(np.median(diff_e1))
        w_l10_e2 = float(np.median(diff_e2))

        # Associated point forecaster diagnostics
        pf_name = _METHOD_TO_POINT[meth]
        pf_psi = pt_preds[pf_name]
        pf_l10 = np.asarray(psi_to_log10p(pf_psi), dtype=np.float64)
        finite_pf = np.isfinite(pf_l10) & np.isfinite(w_realised_log10p)
        if np.any(finite_pf):
            err_w = pf_l10[finite_pf] - w_realised_log10p[finite_pf]
            mae_w = float(np.mean(np.abs(err_w)))
            within_1oom = float(np.mean(np.abs(err_w) <= 1.0))
            underest_w = float(np.mean(pf_psi < w_realised))
        else:
            mae_w = float("nan")
            within_1oom = float("nan")
            underest_w = float(np.mean(pf_psi < w_realised))
        finite_q = np.isfinite(pf_l10)
        bias_q = (
            float(np.mean(pf_l10[finite_q] - q_true_log10p))
            if (np.any(finite_q) and math.isfinite(q_true_log10p))
            else float("nan")
        )

        rows.append(
            CellMethodRow(
                dataset=dataset,
                target=target,
                pool_size=p_size,
                m=m,
                n=n,
                n_over_p=n / float(p_size),
                hit_max_prob=hit_max,
                rank_null_prob=rank_null,
                reps=reps,
                method=meth,
                e2_label=e2_labels[meth],
                e2_u95_cov=e2_u95_cov,
                e2_u95_se=e2_u95_se,
                e2_u95_ci_lo=e2_u95_cov - 1.96 * e2_u95_se,
                e2_u95_ci_hi=e2_u95_cov + 1.96 * e2_u95_se,
                e2_u95_verdict=coverage_verdict(e2_u95_cov, e2_u95_se, 0.95),
                e2_u95_c_q10=float(e2_u95_q10),
                e2_u95_c_q25=float(e2_u95_q25),
                e2_u95_c_q50=float(e2_u95_q50),
                e2_u95_c_q90=float(e2_u95_q90),
                e2_90_cov=e2_90_cov,
                e2_90_se=e2_90_se,
                e2_90_miss_below=float(np.mean(miss_below_e2)),
                e2_90_miss_above=float(np.mean(miss_above_e2)),
                e2_90_verdict=coverage_verdict(e2_90_cov, e2_90_se, 0.90),
                e1_u95_cov=e1_u95_cov,
                e1_u95_se=e1_u95_se,
                e1_u95_verdict=coverage_verdict(e1_u95_cov, e1_u95_se, 0.95),
                e1_90_cov=e1_90_cov,
                e1_90_se=e1_90_se,
                e1_90_miss_below=e1_miss_below,
                e1_90_miss_above=e1_miss_above,
                e1_90_verdict=coverage_verdict(e1_90_cov, e1_90_se, 0.90),
                median_log10p_width_e1=w_l10_e1,
                median_log10p_width_e2=w_l10_e2,
                median_psi_width_e1=w_psi_e1,
                median_psi_width_e2=w_psi_e2,
                point_forecaster=pf_name,
                point_bias_log10p_q=bias_q,
                point_mae_log10p_w=mae_w,
                point_within_1oom_w=within_1oom,
                point_underest_rate_w=underest_w,
                true_q_psi=q_true_psi,
                true_q_log10p=q_true_log10p,
            )
        )
    return rows


def load_completed_cells(csv_path: Path) -> set[tuple[str, str, int, int]]:
    """Return the set of (dataset, target, m, n) cells that already have all 9 methods recorded."""
    if not csv_path.exists():
        return set()
    counts: dict[tuple[str, str, int, int], set[str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["dataset"], row["target"], int(row["m"]), int(row["n"]))
            counts.setdefault(key, set()).add(row["method"])
    expected = set(METHOD_ORDER)
    return {key for key, meths in counts.items() if expected.issubset(meths)}


def append_cell_rows(csv_path: Path, rows: list[CellMethodRow]) -> None:
    """Append one completed cell's rows to CSV, writing header if file does not exist."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(rows[0]).keys())
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def run_study_grid(
    pools: dict[tuple[str, str], NDArray[np.float64]],
    out_csv: Path,
    m_grid: tuple[int, ...] = DEFAULT_M_GRID,
    n_grid: tuple[int, ...] = DEFAULT_N_GRID,
    reps: int = DEFAULT_REPS,
    k: int = DEFAULT_K,
    seed: int = 20261121,
    pivot_dir: Path | None = None,
    pivot_draws: int = DEFAULT_PIVOT_DRAWS,
    n_boot: int = 2000,
    n_bayes: int = 4000,
    i7_grid_size: int = 400,
    workers: int | None = None,
    cap_n_by_pool: bool = True,
) -> list[CellMethodRow]:
    """Run checkpointed coverage study across pools x m_grid x n_grid, skipping completed cells."""
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    pivot_cache = PivotCache(cache_dir=pivot_dir, n_draws=pivot_draws, seed=seed)
    done = load_completed_cells(out_csv)

    all_new_rows: list[CellMethodRow] = []
    for (dataset, target), sorted_pool in pools.items():
        p_size = len(sorted_pool)
        max_n = p_size // 20 if cap_n_by_pool else max(n_grid)
        # Deduplicate effective n values if capping collapses multiple entries
        effective_ns: list[int] = []
        for n_req in n_grid:
            n_eff = min(n_req, max_n) if cap_n_by_pool else n_req
            if n_eff >= 100 and n_eff not in effective_ns:
                effective_ns.append(n_eff)

        for m in m_grid:
            for n in effective_ns:
                key = (dataset, target, m, n)
                if key in done:
                    continue
                t0 = time.perf_counter()
                rows = run_cell(
                    sorted_pool=sorted_pool,
                    dataset=dataset,
                    target=target,
                    m=m,
                    n=n,
                    pivot_cache=pivot_cache,
                    reps=reps,
                    k=k,
                    seed=seed,
                    n_boot=n_boot,
                    n_bayes=n_bayes,
                    i7_grid_size=i7_grid_size,
                    workers=workers,
                )
                append_cell_rows(out_csv, rows)
                done.add(key)
                all_new_rows.extend(rows)
                dt = time.perf_counter() - t0
                i3 = next(r for r in rows if r.method == "I3")
                i7 = next(r for r in rows if r.method == "I7")
                print(
                    f"[study] {dataset}/{target} m={m} n={n} (n/P={n / p_size:.4f}) "
                    f"done in {dt:.1f}s | E2 U95: I3={i3.e2_u95_cov:.3f} ({i3.e2_u95_verdict}), "
                    f"I7={i7.e2_u95_cov:.3f} ({i7.e2_u95_verdict})",
                    flush=True,
                )
    return all_new_rows
