"""Tests for checkpointing and idempotent resume of study cells."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from tailbound.intervals import METHOD_ORDER
from tailbound.study import load_completed_cells, run_study_grid


def test_study_resume_adds_no_duplicate_rows_and_finishes_partial(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    pool = np.sort(rng.standard_exponential(size=50_000))
    pools = {("synthetic", "exp"): pool}
    out_csv = tmp_path / "study.csv"
    pivot_dir = tmp_path / "pivots"

    # Run first cell only (m=100, n=1000)
    run_study_grid(
        pools=pools,
        out_csv=out_csv,
        m_grid=(100,),
        n_grid=(1000,),
        reps=20,
        pivot_dir=pivot_dir,
        pivot_draws=20_000,
        n_boot=200,
        n_bayes=400,
        i7_grid_size=80,
        workers=1,
    )
    assert load_completed_cells(out_csv) == {("synthetic", "exp", 100, 1000)}
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows_first = list(csv.DictReader(f))
    assert len(rows_first) == len(METHOD_ORDER)

    # Rerunning the exact same grid must add ZERO rows
    new_rows = run_study_grid(
        pools=pools,
        out_csv=out_csv,
        m_grid=(100,),
        n_grid=(1000,),
        reps=20,
        pivot_dir=pivot_dir,
        pivot_draws=20_000,
        n_boot=200,
        n_bayes=400,
        i7_grid_size=80,
        workers=1,
    )
    assert new_rows == []
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows_rerun = list(csv.DictReader(f))
    assert len(rows_rerun) == len(METHOD_ORDER)

    # Expanding grid to two cells finishes with exactly 2 * 9 = 18 rows
    run_study_grid(
        pools=pools,
        out_csv=out_csv,
        m_grid=(100, 300),
        n_grid=(1000,),
        reps=20,
        pivot_dir=pivot_dir,
        pivot_draws=20_000,
        n_boot=200,
        n_bayes=400,
        i7_grid_size=80,
        workers=1,
    )
    assert load_completed_cells(out_csv) == {
        ("synthetic", "exp", 100, 1000),
        ("synthetic", "exp", 300, 1000),
    }
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows_final = list(csv.DictReader(f))
    assert len(rows_final) == 2 * len(METHOD_ORDER)
