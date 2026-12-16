"""Command-line interface for tailbound."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tailbound.exact import rank_exceedance_prob
from tailbound.study import (
    DEFAULT_M_GRID,
    DEFAULT_N_GRID,
    DEFAULT_REPS,
    run_study_grid,
)
from tailbound.synthetic import (
    DEFAULT_SYNTHETIC_POOL_SIZE,
    SYNTHETIC_POPULATIONS,
    generate_synthetic_pool,
)


def _cmd_rankprob(args: argparse.Namespace) -> int:
    frac = rank_exceedance_prob(args.m, args.n)
    print(f"{frac.numerator}/{frac.denominator}")
    return 0


def _cmd_synthetic(args: argparse.Namespace) -> int:
    pops = tuple(args.populations) if args.populations else SYNTHETIC_POPULATIONS
    m_grid = tuple(args.m_grid) if args.m_grid else DEFAULT_M_GRID
    n_grid = tuple(args.n_grid) if args.n_grid else DEFAULT_N_GRID
    pools = {
        ("synthetic", pop): generate_synthetic_pool(pop, pool_size=args.pool_size, seed=args.seed)
        for pop in pops
    }
    run_study_grid(
        pools=pools,
        out_csv=Path(args.out),
        m_grid=m_grid,
        n_grid=n_grid,
        reps=args.reps,
        seed=args.seed,
        pivot_dir=Path(args.pivot_dir) if args.pivot_dir else None,
        workers=args.workers,
    )
    return 0


def _cmd_pool(args: argparse.Namespace) -> int:
    from tailbound.pool import build_wildchat_pool

    build_wildchat_pool(
        out_parquet=Path(args.out),
        manifest_path=Path(args.manifest),
        model_id=args.model,
        model_revision=args.model_revision,
        dataset_id=args.dataset,
        dataset_revision=args.dataset_revision,
        max_prompts=args.max_prompts,
        max_tokens=args.max_tokens,
    )
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    from tailbound.score import run_scoring_pipeline

    run_scoring_pipeline(
        pool_parquet=Path(args.pool),
        out_dir=Path(args.out_dir),
        manifest_path=Path(args.manifest),
        targets_path=Path(args.targets),
        model_id=args.model,
        model_revision=args.model_revision,
        chunk_size=args.chunk_size,
        max_prompts=args.max_prompts,
        calibrate_only=args.calibrate_only,
        batch_max_tokens=args.batch_max_tokens,
    )
    return 0


def _cmd_study(args: argparse.Namespace) -> int:
    from tailbound.score import load_scored_pools

    pools = load_scored_pools(Path(args.scores_dir), dataset_label=args.dataset_label)
    m_grid = tuple(args.m_grid) if args.m_grid else DEFAULT_M_GRID
    n_grid = tuple(args.n_grid) if args.n_grid else DEFAULT_N_GRID
    run_study_grid(
        pools=pools,
        out_csv=Path(args.out),
        m_grid=m_grid,
        n_grid=n_grid,
        reps=args.reps,
        seed=args.seed,
        pivot_dir=Path(args.pivot_dir) if args.pivot_dir else None,
        workers=args.workers,
        cap_n_by_pool=True,
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from tailbound.report import generate_report

    generate_report(
        study_csv=Path(args.study),
        synthetic_csv=Path(args.synthetic),
        out_md=Path(args.out),
        manifest_path=Path(args.manifest) if args.manifest else None,
        scores_dir=Path(args.scores_dir) if args.scores_dir else None,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tailbound", description="EVT interval coverage audit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rp = sub.add_parser("rankprob", help="Exact distribution-free P(W_n > V_m) as a Fraction")
    p_rp.add_argument("--m", type=int, required=True)
    p_rp.add_argument("--n", type=int, required=True)
    p_rp.set_defaults(func=_cmd_rankprob)

    p_syn = sub.add_parser("synthetic", help="Run 4-population synthetic coverage study")
    p_syn.add_argument("--out", default="results/synthetic_study.csv")
    p_syn.add_argument("--pool-size", type=int, default=DEFAULT_SYNTHETIC_POOL_SIZE)
    p_syn.add_argument("--reps", type=int, default=DEFAULT_REPS)
    p_syn.add_argument("--seed", type=int, default=20261121)
    p_syn.add_argument("--pivot-dir", default="data/pivots")
    p_syn.add_argument("--workers", type=int, default=None)
    p_syn.add_argument("--populations", nargs="*", default=None)
    p_syn.add_argument("--m-grid", type=int, nargs="*", default=None)
    p_syn.add_argument("--n-grid", type=int, nargs="*", default=None)
    p_syn.set_defaults(func=_cmd_synthetic)

    p_pool = sub.add_parser("pool", help="Build deduplicated English WildChat prompt pool")
    p_pool.add_argument("--out", default="data/pool.parquet")
    p_pool.add_argument("--manifest", default="data/manifest.json")
    p_pool.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_pool.add_argument("--model-revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    p_pool.add_argument("--dataset", default="allenai/WildChat-4.8M")
    p_pool.add_argument("--dataset-revision", default="c827c6df8fcf008219ffaffa4d1dd77491099367")
    p_pool.add_argument("--max-prompts", type=int, default=None)
    p_pool.add_argument("--max-tokens", type=int, default=256)
    p_pool.set_defaults(func=_cmd_pool)

    p_score = sub.add_parser("score", help="Score pool prompts on GPU with checkpointed chunks")
    p_score.add_argument("--pool", default="data/pool.parquet")
    p_score.add_argument("--out-dir", default="data/scores")
    p_score.add_argument("--manifest", default="data/manifest.json")
    p_score.add_argument("--targets", default="targets.toml")
    p_score.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p_score.add_argument("--model-revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    p_score.add_argument("--chunk-size", type=int, default=10_000)
    p_score.add_argument("--max-prompts", type=int, default=None)
    p_score.add_argument("--calibrate-only", action="store_true")
    p_score.add_argument("--batch-max-tokens", type=int, default=16_384)
    p_score.set_defaults(func=_cmd_score)

    p_st = sub.add_parser("study", help="Run real-pool coverage study from scored chunks")
    p_st.add_argument("--scores-dir", default="data/scores")
    p_st.add_argument("--out", default="results/study.csv")
    p_st.add_argument("--dataset-label", default="qwen3-0.6b")
    p_st.add_argument("--reps", type=int, default=DEFAULT_REPS)
    p_st.add_argument("--seed", type=int, default=20261121)
    p_st.add_argument("--pivot-dir", default="data/pivots")
    p_st.add_argument("--workers", type=int, default=None)
    p_st.add_argument("--m-grid", type=int, nargs="*", default=None)
    p_st.add_argument("--n-grid", type=int, nargs="*", default=None)
    p_st.set_defaults(func=_cmd_study)

    p_rep = sub.add_parser("report", help="Generate results/REPORT.md")
    p_rep.add_argument("--study", default="results/study.csv")
    p_rep.add_argument("--synthetic", default="results/synthetic_study.csv")
    p_rep.add_argument("--out", default="results/REPORT.md")
    p_rep.add_argument("--manifest", default="data/manifest.json")
    p_rep.add_argument("--scores-dir", default="data/scores")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
