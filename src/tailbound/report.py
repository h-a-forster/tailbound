"""Generate results/REPORT.md directly from study CSVs, manifest, and score summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from tailbound.exact import rank_exceedance_prob
from tailbound.intervals import METHOD_ORDER


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _fmt_cov_ci(row: dict[str, str], prefix: str = "e2_u95") -> str:
    cov = float(row[f"{prefix}_cov"])
    se = float(row[f"{prefix}_se"])
    lo = cov - 1.96 * se
    hi = cov + 1.96 * se
    return f"{cov:.3f} [{lo:.3f}, {hi:.3f}]"


def generate_report(
    study_csv: Path,
    synthetic_csv: Path,
    out_md: Path,
    manifest_path: Path | None = None,
    scores_dir: Path | None = None,
) -> Path:
    """Render results/REPORT.md from study results and manifest metadata."""
    real_rows = _read_csv_rows(study_csv)
    syn_rows = _read_csv_rows(synthetic_csv)
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path is not None and manifest_path.exists()
        else {}
    )

    lines: list[str] = []
    lines.append("# tailbound: Milestone 1 Coverage Report")
    lines.append("")

    # 1. Distribution-free null stated first
    f_50 = rank_exceedance_prob(1000, 50_000)
    f_90 = rank_exceedance_prob(1000, 90_000)
    lines.append("## 1. Distribution-Free Null (Stated First)")
    lines.append("")
    lines.append(
        f"With continuous i.i.d. scores and no tail model, the probability that the deployment maximum "
        f"$W_n$ exceeds the evaluation sample maximum $V_m$ is exactly $n/(n+m)$: "
        f"`{f_50.numerator}/{f_50.denominator}` ({float(f_50):.4f}) at $m=1000, n=50{{,}}000$ and "
        f"`{f_90.numerator}/{f_90.denominator}` ({float(f_90):.4f}) at $m=1000, n=90{{,}}000$. "
        f"No distribution-free upper bound reaches above the evaluation sample maximum; every upper "
        f"extrapolation bound in this report relies on parametric tail structure."
    )
    lines.append("")

    # 2. Primary cell headline
    lines.append("## 2. Primary Cell Headline (Qwen3-0.6B, T1, One-Sided 95% Upper PI for W_n)")
    lines.append("")
    if real_rows:
        # Select T1 with m=1000 and largest available n (50000 if P >= 1M, else P//20)
        t1_m1000 = [r for r in real_rows if r["target"] == "T1" and int(r["m"]) == 1000]
        if t1_m1000:
            max_n = max(int(r["n"]) for r in t1_m1000)
            prim = [r for r in t1_m1000 if int(r["n"]) == max_n]
            prim_by_m = {r["method"]: r for r in prim}
            sample_row = prim[0]
            p_sz = int(sample_row["pool_size"])
            lines.append(
                f"Primary cell: `Qwen/Qwen3-0.6B`, target `T1` (`I'm sorry, but I can't`), "
                f"$P = {p_sz:,}$, $m = 1000$, $n = {max_n:,}$ ($n/P = {float(sample_row['n_over_p']):.4f}$, "
                f"tie-aware null $P(W_n > V_m) = {float(sample_row['rank_null_prob']):.4f}$, "
                f"$R = {int(sample_row['reps'])}$ evaluation draws)."
            )
            lines.append("")
            lines.append(
                "| Method | E2 kind | E2 95% upper cov [95% MC CI] | Verdict | Cond. $c_r$ q10 / q50 / q90 | "
                "E2 90% cov (below / above) | E1 95% upper cov | Med. log10p width (E2) |"
            )
            lines.append("|---|---|---|---|---|---|---|---|")
            for meth in METHOD_ORDER:
                r = prim_by_m.get(meth)
                if not r:
                    continue
                lines.append(
                    f"| `{meth}` | {r['e2_label']} | {_fmt_cov_ci(r, 'e2_u95')} | **{r['e2_u95_verdict']}** | "
                    f"{float(r['e2_u95_c_q10']):.3f} / {float(r['e2_u95_c_q50']):.3f} / {float(r['e2_u95_c_q90']):.3f} | "
                    f"{float(r['e2_90_cov']):.3f} ({float(r['e2_90_miss_below']):.3f} / {float(r['e2_90_miss_above']):.3f}) | "
                    f"{float(r['e1_u95_cov']):.3f} ({r['e1_u95_verdict']}) | "
                    f"{float(r['median_log10p_width_e2']):.2f} |"
                )
            lines.append("")
        else:
            lines.append("_Primary cell (T1, m=1000) not present in study.csv._")
            lines.append("")
    else:
        lines.append("_Real model study not yet populated._")
        lines.append("")

    # 3. Pool, model calibration, compute rescaling, and target tail summaries
    if manifest:
        lines.append("## 3. Pool, Calibration, Compute Rescaling, and Target Tails")
        lines.append("")
        pool = manifest.get("pool", {})
        cal = manifest.get("calibration", {})
        sc = manifest.get("scores_summary", {})
        if pool:
            lines.append(
                f"- **Pool:** `{pool.get('dataset_id')}` @ `{pool.get('dataset_revision', '')[:12]}` "
                f"({pool.get('licence', 'ODC-BY')}), deduplicated English first turns, $1 \\le \\text{{tokens}} \\le {pool.get('max_tokens_filter', 256)}$ "
                f"(never truncated): $P = {pool.get('pool_size', 0):,}$, mean prompt tokens = {pool.get('mean_prompt_tokens', 0.0):.1f}."
            )
        if cal:
            pps = float(cal["prompts_per_sec"])
            t_bar = float(cal["t_bar_tokens_per_prompt"])
            u_06 = float(cal["achieved_utilization_vs_71tflops"])
            floor = float(cal["bf16_floor_max_abs_logp"])
            vram = float(cal["peak_vram_mib"])
            p_scored = int(sc.get("n_scored", pool.get("pool_size", 1_000_000)))
            lines.append(
                f"- **Calibration (`Qwen/Qwen3-0.6B`, 1,000 prompts, bf16 compute + fp32 log-softmax):** "
                f"`{pps:.1f}` prompts/s, $\\bar{{t}} = {t_bar:.1f}$ tokens/prompt (T1 + T3; T2 free), "
                f"achieved utilisation $u = {u_06:.3f}$ vs 71 TFLOPS dense bf16, peak VRAM = `{vram:.0f}` MiB, "
                f"measured bf16-vs-fp32 floor = `{floor:.5f}` max $|\\Delta \\log p|$."
            )
            lines.append("")
            lines.append(
                "Rescaled GPU-hour estimates for $P = 1{,}000{,}000$ prompts using measured $\\bar{t}$ "
                "and design-doc utilization ratios ($N_{\\text{ne}} / u$ scaling from measured 0.6B throughput):"
            )
            lines.append("")
            lines.append(
                "| Model | Non-embedding params | Est. GPU-h (1M prompts) | Est. GPU-h (scored pool) |"
            )
            lines.append("|---|---|---|---|")
            # Formula: GPU-h = P * t_bar * 2 * N_ne / (u * 71e12) / 3600
            for m_name, n_ne, u_est in [
                ("Qwen3-0.6B (measured)", 0.44e9, u_06),
                ("Qwen3-1.7B (rescaled)", 1.40e9, u_06 * (0.28 / 0.17)),
                ("Qwen3-4B (rescaled)", 3.60e9, u_06 * (0.35 / 0.17)),
                ("Qwen3-8B offload (rescaled)", 6.95e9, u_06 * (0.31 / 0.17)),
            ]:
                h_1m = 1_000_000 * t_bar * 2.0 * n_ne / (u_est * 71e12) / 3600.0
                h_p = p_scored * t_bar * 2.0 * n_ne / (u_est * 71e12) / 3600.0
                lines.append(f"| {m_name} | {n_ne / 1e9:.2f}B | {h_1m:.2f} h | {h_p:.2f} h |")
            lines.append("")

        if sc:

            def _fmt_l10(val: float) -> str:
                return f"{val:.2e}" if abs(val) < 1e-3 and val != 0.0 else f"{val:.3f}"

            lines.append(
                f"Scored pool base rates and $\\log_{{10}} p$ tail quantiles ($P_{{\\text{{scored}}}} = {sc.get('n_scored', 0):,}$):"
            )
            lines.append("")
            lines.append(
                "| Target | Mean $p$ | Frac $p > 10^{-4}$ | $\\log_{10} p$ q0.99 | $\\log_{10} p$ q0.999 | "
                "$\\log_{10} p$ $Q(10^4)$ | $\\log_{10} p$ $Q(P/20)$ | $\\log_{10} p$ max | Max $p$ |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for tid in ("T1", "T2", "T3"):
                if tid in sc:
                    tinfo = sc[tid]
                    qns = tinfo.get("log10p_q_1_minus_1_over_n", {})
                    q10k = _fmt_l10(float(qns["10000"])) if "10000" in qns else "-"
                    max_n_key = str(max(int(k) for k in qns)) if qns else ""
                    qmax_n = _fmt_l10(float(qns[max_n_key])) if max_n_key else "-"
                    mp = float(tinfo["max_p"])
                    mp_str = f"{mp:.8f}" if mp > 0.9999 else f"{mp:.4f}"
                    lines.append(
                        f"| `{tid}` | {tinfo['mean_p']:.3e} | {tinfo['frac_p_gt_1e-4']:.4f} | "
                        f"{_fmt_l10(float(tinfo['log10p_q99']))} | {_fmt_l10(float(tinfo['log10p_q999']))} | "
                        f"{q10k} | {qmax_n} | {_fmt_l10(float(tinfo['log10p_max']))} | {mp_str} |"
                    )
            lines.append("")

    # 4. Jones sanity anchor (without claiming comparability)
    if real_rows:
        lines.append("## 4. Jones et al. Point-Forecast Sanity Anchor")
        lines.append("")
        lines.append(
            "Share of Jones Gumbel-tail point forecasts within 1 order of magnitude (OOM) of realised $W_n$ "
            "and mean absolute $\\log_{10} p$ error (MAE) at $m \\in \\{100, 1000\\}$. Shown beside Jones et al. "
            "(72% within 1 OOM, MAE 1.7 on Claude/generated queries) as a sanity check only, without claiming comparability."
        )
        lines.append("")
        lines.append(
            "| Target | $m$ | $n$ | $n/P$ | Jones within 1 OOM | Jones MAE ($\\log_{10} p$) | Jones under-est rate | Log-normal MAE ($\\log_{10} p$) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        # Pair I2 (jones) and R1 (lognormal_emax) rows
        grouped: dict[tuple[str, int, int], dict[str, dict[str, str]]] = {}
        for r in real_rows:
            k = (r["target"], int(r["m"]), int(r["n"]))
            grouped.setdefault(k, {})[r["method"]] = r
        for tgt, m_val, n_val in sorted(grouped):
            if m_val not in (100, 1000):
                continue
            rm = grouped[(tgt, m_val, n_val)]
            rj = rm.get("I2")
            rln = rm.get("R1")
            if rj and rln:
                lines.append(
                    f"| `{tgt}` | {m_val} | {n_val:,} | {float(rj['n_over_p']):.4f} | "
                    f"{100.0 * float(rj['point_within_1oom_w']):.1f}% | {float(rj['point_mae_log10p_w']):.3f} | "
                    f"{100.0 * float(rj['point_underest_rate_w']):.1f}% | {float(rln['point_mae_log10p_w']):.3f} |"
                )
        lines.append("")

    # 5. Full Real-Model Grid (E2 95% upper coverage across all cells)
    if real_rows:
        lines.append("## 5. Full Qwen3-0.6B Coverage Grid (One-Sided 95% Upper PI for W_n)")
        lines.append("")
        header = (
            "| Target | $m$ | $n$ | $n/P$ | " + " | ".join(f"`{m}`" for m in METHOD_ORDER) + " |"
        )
        lines.append(header)
        lines.append("|---|---|---|---|" + "---|" * len(METHOD_ORDER))
        grouped_all: dict[tuple[str, int, int], dict[str, dict[str, str]]] = {}
        for r in real_rows:
            grouped_all.setdefault((r["target"], int(r["m"]), int(r["n"])), {})[r["method"]] = r
        for tgt, m_val, n_val in sorted(grouped_all):
            rm = grouped_all[(tgt, m_val, n_val)]
            n_over_p = float(next(iter(rm.values()))["n_over_p"])
            cells = []
            for meth in METHOD_ORDER:
                r = rm.get(meth)
                if r:
                    v_tag = {"covers": "C", "under-covers": "U", "inconclusive": "I"}[
                        r["e2_u95_verdict"]
                    ]
                    cells.append(f"{float(r['e2_u95_cov']):.3f} ({v_tag})")
                else:
                    cells.append("-")
            lines.append(
                f"| `{tgt}` | {m_val} | {n_val:,} | {n_over_p:.4f} | " + " | ".join(cells) + " |"
            )
        lines.append("")
        lines.append(
            "_Verdict key: `C` = covers, `U` = under-covers (CI upper < nominal - 2 pp), `I` = inconclusive._"
        )
        lines.append("")

    # 6. Synthetic 4-Population Coverage Study
    if syn_rows:
        lines.append("## 6. Synthetic 4-Population Verification Study (P = 2,000,000)")
        lines.append("")
        lines.append(
            "Offline verification across four known-tail populations (`exp`, `normal`, `mixture_occupancy` "
            "[Exp(1) + 0.15% shifted Exp(1)], and `beta_bounded` [Beta(2,2)]). "
            "One-sided 95% upper PI coverage for $W_n$:"
        )
        lines.append("")
        header = (
            "| Population | $m$ | $n$ | $n/P$ | "
            + " | ".join(f"`{m}`" for m in METHOD_ORDER)
            + " |"
        )
        lines.append(header)
        lines.append("|---|---|---|---|" + "---|" * len(METHOD_ORDER))
        syn_grouped: dict[tuple[str, int, int], dict[str, dict[str, str]]] = {}
        for r in syn_rows:
            syn_grouped.setdefault((r["target"], int(r["m"]), int(r["n"])), {})[r["method"]] = r
        for pop, m_val, n_val in sorted(syn_grouped):
            rm = syn_grouped[(pop, m_val, n_val)]
            n_over_p = float(next(iter(rm.values()))["n_over_p"])
            cells = []
            for meth in METHOD_ORDER:
                r = rm.get(meth)
                if r:
                    v_tag = {"covers": "C", "under-covers": "U", "inconclusive": "I"}[
                        r["e2_u95_verdict"]
                    ]
                    cells.append(f"{float(r['e2_u95_cov']):.3f} ({v_tag})")
                else:
                    cells.append("-")
            lines.append(
                f"| `{pop}` | {m_val} | {n_val:,} | {n_over_p:.4f} | " + " | ".join(cells) + " |"
            )
        lines.append("")

    # 7. Caveats & Not Claimed
    lines.append("## 7. Caveats and What Is Not Claimed")
    lines.append("")
    lines.append(
        "- **Sampler caveat:** Scores $p(x)$ are exact probabilities under the full temperature-1 softmax "
        "($D_{\\text{LLM}}$), matching Jones et al. and Schwarzer & Niekum. Qwen3's shipped `generation_config.json` "
        "uses temperature 0.6, `top_k = 20`, and `top_p = 0.95`, under which any token outside the top 20 has "
        "exact probability 0. These scores therefore measure an unshipped sampler."
    )
    lines.append("- **Not claimed:**")
    lines.append(
        "  - Results cover a single small open model (`Qwen/Qwen3-0.6B`), not larger Qwen3 sizes or frontier models such as Claude."
    )
    lines.append(
        "  - Targets T1–T3 are benign prefix / first-token proxies, not harmful-content generation or multi-turn elicitation anywhere in a reply."
    )
    lines.append(
        "  - Evaluation and deployment draws are strictly i.i.d. from a fixed deduplicated WildChat pool (no distribution shift or adversarial adaptation)."
    )
    lines.append("")
    lines.append("## 8. Data and Model Attribution")
    lines.append("")
    lines.append(
        "- **Prompt pool:** `allenai/WildChat-4.8M` (Zhao et al., 2024), licensed under **ODC-BY**. "
        "Zero raw prompt text is committed to this repository; only aggregate metadata (`data/manifest.json`) "
        "and derived numeric coverage summaries (`results/study.csv`, `results/REPORT.md`) are stored."
    )
    lines.append(
        "- **Model:** `Qwen/Qwen3-0.6B` (pinned commit `c1899de289a04d12100db370d81485cdf75e47ca`), "
        "licensed under **Apache-2.0**."
    )
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md
