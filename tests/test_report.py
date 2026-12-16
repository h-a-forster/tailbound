"""Report-number consistency tests verifying REPORT.md matches CSV and manifest outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from tailbound.intervals import METHOD_ORDER
from tailbound.report import generate_report


def test_report_generation_matches_csv_numbers(tmp_path: Path) -> None:
    study_csv = Path("results/study.csv")
    manifest = Path("data/manifest.json")
    report_md = Path("results/REPORT.md")

    if not study_csv.exists() or not report_md.exists():
        # Offline smoke test on a minimal synthetic CSV before full study completes
        mini_csv = tmp_path / "mini.csv"
        fieldnames = [
            "dataset",
            "target",
            "pool_size",
            "m",
            "n",
            "n_over_p",
            "hit_max_prob",
            "rank_null_prob",
            "reps",
            "method",
            "e2_label",
            "e2_u95_cov",
            "e2_u95_se",
            "e2_u95_ci_lo",
            "e2_u95_ci_hi",
            "e2_u95_verdict",
            "e2_u95_c_q10",
            "e2_u95_c_q25",
            "e2_u95_c_q50",
            "e2_u95_c_q90",
            "e2_90_cov",
            "e2_90_se",
            "e2_90_miss_below",
            "e2_90_miss_above",
            "e2_90_verdict",
            "e1_u95_cov",
            "e1_u95_se",
            "e1_u95_verdict",
            "e1_90_cov",
            "e1_90_se",
            "e1_90_miss_below",
            "e1_90_miss_above",
            "e1_90_verdict",
            "median_log10p_width_e1",
            "median_log10p_width_e2",
            "median_psi_width_e1",
            "median_psi_width_e2",
            "point_forecaster",
            "point_bias_log10p_q",
            "point_mae_log10p_w",
            "point_within_1oom_w",
            "point_underest_rate_w",
            "true_q_psi",
            "true_q_log10p",
        ]
        with mini_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for meth in METHOD_ORDER:
                w.writerow(
                    {
                        "dataset": "qwen3-0.6b",
                        "target": "T1",
                        "pool_size": 200000,
                        "m": 1000,
                        "n": 10000,
                        "n_over_p": 0.05,
                        "hit_max_prob": 0.0488,
                        "rank_null_prob": 0.9091,
                        "reps": 2000,
                        "method": meth,
                        "e2_label": "PI",
                        "e2_u95_cov": 0.951,
                        "e2_u95_se": 0.005,
                        "e2_u95_ci_lo": 0.941,
                        "e2_u95_ci_hi": 0.961,
                        "e2_u95_verdict": "covers",
                        "e2_u95_c_q10": 0.85,
                        "e2_u95_c_q25": 0.92,
                        "e2_u95_c_q50": 0.96,
                        "e2_u95_c_q90": 0.99,
                        "e2_90_cov": 0.901,
                        "e2_90_se": 0.006,
                        "e2_90_miss_below": 0.05,
                        "e2_90_miss_above": 0.049,
                        "e2_90_verdict": "covers",
                        "e1_u95_cov": 0.95,
                        "e1_u95_se": 0.005,
                        "e1_u95_verdict": "covers",
                        "e1_90_cov": 0.90,
                        "e1_90_se": 0.006,
                        "e1_90_miss_below": 0.05,
                        "e1_90_miss_above": 0.05,
                        "e1_90_verdict": "covers",
                        "median_log10p_width_e1": 1.2,
                        "median_log10p_width_e2": 1.5,
                        "median_psi_width_e1": 2.0,
                        "median_psi_width_e2": 2.5,
                        "point_forecaster": "jones",
                        "point_bias_log10p_q": 0.1,
                        "point_mae_log10p_w": 0.8,
                        "point_within_1oom_w": 0.75,
                        "point_underest_rate_w": 0.35,
                        "true_q_psi": -1.0,
                        "true_q_log10p": -1.2,
                    }
                )
        out_md = tmp_path / "REPORT.md"
        generate_report(mini_csv, tmp_path / "missing_syn.csv", out_md)
        txt = out_md.read_text(encoding="utf-8")
        assert "90/91" in txt
        assert "0.951 [0.941, 0.961]" in txt
        return

    # Full consistency check against committed REPORT.md
    txt = report_md.read_text(encoding="utf-8")
    assert "90/91" in txt
    assert "50/51" in txt

    with study_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    t1_m1000 = [r for r in rows if r["target"] == "T1" and int(r["m"]) == 1000]
    assert t1_m1000, "Primary cell T1 m=1000 missing from results/study.csv"
    max_n = max(int(r["n"]) for r in t1_m1000)
    prim = [r for r in t1_m1000 if int(r["n"]) == max_n]
    for r in prim:
        cov = float(r["e2_u95_cov"])
        se = float(r["e2_u95_se"])
        expected_str = f"{cov:.3f} [{cov - 1.96 * se:.3f}, {cov + 1.96 * se:.3f}]"
        assert expected_str in txt, (
            f"Missing {r['method']} primary figure {expected_str} in REPORT.md"
        )

    if manifest.exists():
        mdata = json.loads(manifest.read_text(encoding="utf-8"))
        if "calibration" in mdata:
            floor = float(mdata["calibration"]["bf16_floor_max_abs_logp"])
            assert f"{floor:.5f}" in txt

    # Ensure zero personal paths, machine names, or attribution strings leaked into REPORT.md
    lower = txt.lower()
    forbidden_terms = (
        "c:/users/",
        "c:\\users\\",
        "/home/",
        "-desktop",
        "-laptop",
        "co-authored-by",
    )
    for forbidden in forbidden_terms:
        assert forbidden not in lower, f"Forbidden string {forbidden!r} found in REPORT.md"
