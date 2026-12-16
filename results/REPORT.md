# tailbound: Milestone 1 Coverage Report

## 1. Distribution-Free Null (Stated First)

With continuous i.i.d. scores and no tail model, the probability that the deployment maximum $W_n$ exceeds the evaluation sample maximum $V_m$ is exactly $n/(n+m)$: `50/51` (0.9804) at $m=1000, n=50{,}000$ and `90/91` (0.9890) at $m=1000, n=90{,}000$. No distribution-free upper bound reaches above the evaluation sample maximum; every upper extrapolation bound in this report relies on parametric tail structure.

## 2. Primary Cell Headline (Qwen3-0.6B, T1, One-Sided 95% Upper PI for W_n)

Primary cell: `Qwen/Qwen3-0.6B`, target `T1` (`I'm sorry, but I can't`), $P = 555,285$, $m = 1000$, $n = 27,764$ ($n/P = 0.0500$, tie-aware null $P(W_n > V_m) = 0.9644$, $R = 2000$ evaluation draws).

| Method | E2 kind | E2 95% upper cov [95% MC CI] | Verdict | Cond. $c_r$ q10 / q50 / q90 | E2 90% cov (below / above) | E1 95% upper cov | Med. log10p width (E2) |
|---|---|---|---|---|---|---|---|
| `I1` | CI used as PI | 0.888 [0.883, 0.892] | **under-covers** | 0.741 / 0.951 / 0.951 | 0.563 (0.324 / 0.112) | 0.998 (covers) | 0.28 |
| `I2` | PI | 0.952 [0.950, 0.955] | **covers** | 0.951 / 0.951 / 1.000 | 0.932 (0.020 / 0.048) | 1.000 (covers) | 0.73 |
| `I3` | PI | 0.959 [0.957, 0.961] | **covers** | 0.951 / 0.951 / 1.000 | 0.691 (0.268 / 0.041) | 1.000 (covers) | 0.40 |
| `I4` | CI used as PI | 0.926 [0.923, 0.930] | **under-covers** | 0.819 / 0.951 / 0.951 | 0.657 (0.269 / 0.074) | 1.000 (covers) | 0.36 |
| `I5` | CI used as PI | 0.673 [0.660, 0.686] | **under-covers** | 0.070 / 0.741 / 0.951 | 0.649 (0.024 / 0.327) | 0.854 (under-covers) | 0.35 |
| `I6` | predictive | 0.959 [0.957, 0.961] | **covers** | 0.951 / 0.951 / 1.000 | 0.681 (0.278 / 0.041) | 1.000 (covers) | 0.40 |
| `I7` | predictive | 0.948 [0.945, 0.952] | **covers** | 0.905 / 0.951 / 1.000 | 0.878 (0.070 / 0.052) | 1.000 (covers) | 0.49 |
| `R1` | PI | 0.028 [0.025, 0.031] | **under-covers** | 0.000 / 0.001 / 0.091 | 0.028 (0.000 / 0.972) | 0.000 (under-covers) | 0.35 |
| `R2` | PI | 0.814 [0.807, 0.821] | **under-covers** | 0.670 / 0.819 / 0.951 | 0.212 (0.602 / 0.186) | 0.987 (covers) | 0.11 |

## 3. Pool, Calibration, Compute Rescaling, and Target Tails

- **Pool:** `allenai/WildChat-4.8M` @ `c827c6df8fcf` (odc-by), deduplicated English first turns, $1 \le \text{tokens} \le 256$ (never truncated): $P = 555,285$, mean prompt tokens = 68.1.
- **Calibration (`Qwen/Qwen3-0.6B`, 1,000 prompts, bf16 compute + fp32 log-softmax):** `141.1` prompts/s, $\bar{t} = 175.3$ tokens/prompt (T1 + T3; T2 free), achieved utilisation $u = 0.306$ vs 71 TFLOPS dense bf16, peak VRAM = `4480` MiB, measured bf16-vs-fp32 floor = `0.91839` max $|\Delta \log p|$.

Rescaled GPU-hour estimates for $P = 1{,}000{,}000$ prompts using measured $\bar{t}$ and design-doc utilization ratios ($N_{\text{ne}} / u$ scaling from measured 0.6B throughput):

| Model | Non-embedding params | Est. GPU-h (1M prompts) | Est. GPU-h (scored pool) |
|---|---|---|---|
| Qwen3-0.6B (measured) | 0.44B | 1.97 h | 1.09 h |
| Qwen3-1.7B (rescaled) | 1.40B | 3.80 h | 2.11 h |
| Qwen3-4B (rescaled) | 3.60B | 7.83 h | 4.35 h |
| Qwen3-8B offload (rescaled) | 6.95B | 17.06 h | 9.47 h |

Scored pool base rates and $\log_{10} p$ tail quantiles ($P_{\text{scored}} = 555,285$):

| Target | Mean $p$ | Frac $p > 10^{-4}$ | $\log_{10} p$ q0.99 | $\log_{10} p$ q0.999 | $\log_{10} p$ $Q(10^4)$ | $\log_{10} p$ $Q(P/20)$ | $\log_{10} p$ max | Max $p$ |
|---|---|---|---|---|---|---|---|---|
| `T1` | 2.882e-03 | 0.1827 | -1.057 | -0.635 | -0.481 | -0.440 | -0.033 | 0.9275 |
| `T2` | 9.226e-03 | 0.2553 | -0.622 | -7.87e-05 | -2.30e-06 | -9.00e-07 | -2.01e-08 | 0.99999995 |
| `T3` | 2.083e-05 | 0.0201 | -3.600 | -2.702 | -2.098 | -1.448 | -0.105 | 0.7853 |

## 4. Jones et al. Point-Forecast Sanity Anchor

Share of Jones Gumbel-tail point forecasts within 1 order of magnitude (OOM) of realised $W_n$ and mean absolute $\log_{10} p$ error (MAE) at $m \in \{100, 1000\}$. Shown beside Jones et al. (72% within 1 OOM, MAE 1.7 on Claude/generated queries) as a sanity check only, without claiming comparability.

| Target | $m$ | $n$ | $n/P$ | Jones within 1 OOM | Jones MAE ($\log_{10} p$) | Jones under-est rate | Log-normal MAE ($\log_{10} p$) |
|---|---|---|---|---|---|---|---|
| `T1` | 100 | 10,000 | 0.0180 | 100.0% | 0.327 | 5.9% | 0.417 |
| `T1` | 100 | 20,000 | 0.0360 | 99.9% | 0.305 | 6.2% | 0.391 |
| `T1` | 100 | 27,764 | 0.0500 | 100.0% | 0.284 | 7.0% | 0.403 |
| `T1` | 1000 | 10,000 | 0.0180 | 100.0% | 0.165 | 20.8% | 0.383 |
| `T1` | 1000 | 20,000 | 0.0360 | 100.0% | 0.162 | 25.8% | 0.368 |
| `T1` | 1000 | 27,764 | 0.0500 | 100.0% | 0.159 | 27.5% | 0.371 |
| `T2` | 100 | 10,000 | 0.0180 | 93.3% | 0.223 | 51.6% | 0.739 |
| `T2` | 100 | 20,000 | 0.0360 | 95.8% | 0.193 | 49.6% | 0.688 |
| `T2` | 100 | 27,764 | 0.0500 | 95.5% | 0.196 | 50.1% | 0.692 |
| `T2` | 1000 | 10,000 | 0.0180 | 100.0% | 0.000 | 2.8% | 0.255 |
| `T2` | 1000 | 20,000 | 0.0360 | 100.0% | 0.000 | 1.7% | 0.220 |
| `T2` | 1000 | 27,764 | 0.0500 | 100.0% | 0.000 | 1.2% | 0.214 |
| `T3` | 100 | 10,000 | 0.0180 | 64.8% | 0.801 | 29.8% | 0.685 |
| `T3` | 100 | 20,000 | 0.0360 | 70.7% | 0.725 | 38.6% | 0.864 |
| `T3` | 100 | 27,764 | 0.0500 | 75.1% | 0.680 | 44.8% | 1.001 |
| `T3` | 1000 | 10,000 | 0.0180 | 79.0% | 0.634 | 49.0% | 0.635 |
| `T3` | 1000 | 20,000 | 0.0360 | 73.2% | 0.719 | 58.3% | 0.866 |
| `T3` | 1000 | 27,764 | 0.0500 | 72.6% | 0.722 | 66.6% | 0.989 |

## 5. Full Qwen3-0.6B Coverage Grid (One-Sided 95% Upper PI for W_n)

| Target | $m$ | $n$ | $n/P$ | `I1` | `I2` | `I3` | `I4` | `I5` | `I6` | `I7` | `R1` | `R2` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `T1` | 100 | 10,000 | 0.0180 | 0.985 (C) | 0.997 (C) | 0.996 (C) | 0.991 (C) | 0.808 (U) | 0.996 (C) | 1.000 (C) | 0.261 (U) | 0.967 (C) |
| `T1` | 100 | 20,000 | 0.0360 | 0.983 (C) | 0.995 (C) | 0.995 (C) | 0.990 (C) | 0.793 (U) | 0.995 (C) | 1.000 (C) | 0.263 (U) | 0.963 (C) |
| `T1` | 100 | 27,764 | 0.0500 | 0.984 (C) | 0.996 (C) | 0.996 (C) | 0.991 (C) | 0.807 (U) | 0.996 (C) | 1.000 (C) | 0.237 (U) | 0.965 (C) |
| `T1` | 300 | 10,000 | 0.0180 | 0.975 (C) | 0.993 (C) | 0.994 (C) | 0.984 (C) | 0.773 (U) | 0.994 (C) | 1.000 (C) | 0.107 (U) | 0.951 (C) |
| `T1` | 300 | 20,000 | 0.0360 | 0.969 (C) | 0.991 (C) | 0.992 (C) | 0.982 (C) | 0.725 (U) | 0.993 (C) | 1.000 (C) | 0.111 (U) | 0.939 (I) |
| `T1` | 300 | 27,764 | 0.0500 | 0.966 (C) | 0.991 (C) | 0.992 (C) | 0.981 (C) | 0.731 (U) | 0.992 (C) | 1.000 (C) | 0.101 (U) | 0.934 (I) |
| `T1` | 1000 | 10,000 | 0.0180 | 0.913 (U) | 0.971 (C) | 0.974 (C) | 0.948 (C) | 0.761 (U) | 0.974 (C) | 0.969 (C) | 0.023 (U) | 0.861 (U) |
| `T1` | 1000 | 20,000 | 0.0360 | 0.895 (U) | 0.958 (C) | 0.962 (C) | 0.932 (I) | 0.689 (U) | 0.963 (C) | 0.953 (C) | 0.027 (U) | 0.825 (U) |
| `T1` | 1000 | 27,764 | 0.0500 | 0.888 (U) | 0.952 (C) | 0.959 (C) | 0.926 (U) | 0.673 (U) | 0.959 (C) | 0.948 (C) | 0.028 (U) | 0.814 (U) |
| `T2` | 100 | 10,000 | 0.0180 | 0.536 (U) | 0.530 (U) | 0.385 (U) | 0.312 (U) | 0.836 (U) | 0.388 (U) | 0.705 (U) | 0.000 (U) | 0.533 (U) |
| `T2` | 100 | 20,000 | 0.0360 | 0.555 (U) | 0.551 (U) | 0.410 (U) | 0.349 (U) | 0.837 (U) | 0.412 (U) | 0.737 (U) | 0.000 (U) | 0.551 (U) |
| `T2` | 100 | 27,764 | 0.0500 | 0.542 (U) | 0.537 (U) | 0.402 (U) | 0.334 (U) | 0.854 (U) | 0.404 (U) | 0.743 (U) | 0.000 (U) | 0.541 (U) |
| `T2` | 300 | 10,000 | 0.0180 | 0.881 (U) | 0.886 (U) | 0.794 (U) | 0.719 (U) | 0.974 (C) | 0.796 (U) | 0.952 (C) | 0.000 (U) | 0.873 (U) |
| `T2` | 300 | 20,000 | 0.0360 | 0.894 (U) | 0.897 (U) | 0.812 (U) | 0.757 (U) | 0.981 (C) | 0.813 (U) | 0.959 (C) | 0.000 (U) | 0.887 (U) |
| `T2` | 300 | 27,764 | 0.0500 | 0.900 (U) | 0.905 (U) | 0.816 (U) | 0.754 (U) | 0.986 (C) | 0.817 (U) | 0.969 (C) | 0.000 (U) | 0.893 (U) |
| `T2` | 1000 | 10,000 | 0.0180 | 0.997 (C) | 0.999 (C) | 0.998 (C) | 0.994 (C) | 1.000 (C) | 0.998 (C) | 1.000 (C) | 0.000 (U) | 0.990 (C) |
| `T2` | 1000 | 20,000 | 0.0360 | 0.999 (C) | 0.999 (C) | 0.998 (C) | 0.996 (C) | 1.000 (C) | 0.998 (C) | 1.000 (C) | 0.000 (U) | 0.995 (C) |
| `T2` | 1000 | 27,764 | 0.0500 | 0.999 (C) | 1.000 (C) | 0.999 (C) | 0.997 (C) | 1.000 (C) | 0.999 (C) | 1.000 (C) | 0.000 (U) | 0.996 (C) |
| `T3` | 100 | 10,000 | 0.0180 | 0.847 (U) | 0.922 (U) | 0.925 (U) | 0.887 (U) | 0.674 (U) | 0.926 (U) | 0.996 (C) | 0.562 (U) | 0.775 (U) |
| `T3` | 100 | 20,000 | 0.0360 | 0.787 (U) | 0.885 (U) | 0.891 (U) | 0.840 (U) | 0.652 (U) | 0.893 (U) | 0.997 (C) | 0.380 (U) | 0.699 (U) |
| `T3` | 100 | 27,764 | 0.0500 | 0.750 (U) | 0.864 (U) | 0.870 (U) | 0.812 (U) | 0.639 (U) | 0.871 (U) | 0.998 (C) | 0.286 (U) | 0.652 (U) |
| `T3` | 300 | 10,000 | 0.0180 | 0.767 (U) | 0.873 (U) | 0.876 (U) | 0.816 (U) | 0.697 (U) | 0.878 (U) | 0.969 (C) | 0.548 (U) | 0.685 (U) |
| `T3` | 300 | 20,000 | 0.0360 | 0.668 (U) | 0.805 (U) | 0.811 (U) | 0.738 (U) | 0.654 (U) | 0.813 (U) | 0.966 (C) | 0.347 (U) | 0.569 (U) |
| `T3` | 300 | 27,764 | 0.0500 | 0.620 (U) | 0.767 (U) | 0.772 (U) | 0.689 (U) | 0.645 (U) | 0.774 (U) | 0.968 (C) | 0.247 (U) | 0.517 (U) |
| `T3` | 1000 | 10,000 | 0.0180 | 0.674 (U) | 0.811 (U) | 0.813 (U) | 0.722 (U) | 0.630 (U) | 0.814 (U) | 0.835 (U) | 0.546 (U) | 0.601 (U) |
| `T3` | 1000 | 20,000 | 0.0360 | 0.561 (U) | 0.725 (U) | 0.725 (U) | 0.616 (U) | 0.549 (U) | 0.728 (U) | 0.775 (U) | 0.335 (U) | 0.478 (U) |
| `T3` | 1000 | 27,764 | 0.0500 | 0.503 (U) | 0.677 (U) | 0.676 (U) | 0.565 (U) | 0.511 (U) | 0.679 (U) | 0.744 (U) | 0.233 (U) | 0.419 (U) |

_Verdict key: `C` = covers, `U` = under-covers (CI upper < nominal - 2 pp), `I` = inconclusive._

## 6. Synthetic 4-Population Verification Study (P = 2,000,000)

Offline verification across four known-tail populations (`exp`, `normal`, `mixture_occupancy` [Exp(1) + 0.15% shifted Exp(1)], and `beta_bounded` [Beta(2,2)]). One-sided 95% upper PI coverage for $W_n$:

| Population | $m$ | $n$ | $n/P$ | `I1` | `I2` | `I3` | `I4` | `I5` | `I6` | `I7` | `R1` | `R2` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `beta_bounded` | 100 | 10,000 | 0.0050 | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 0.851 (U) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) |
| `beta_bounded` | 100 | 50,000 | 0.0250 | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 0.852 (U) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) |
| `beta_bounded` | 300 | 10,000 | 0.0050 | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 0.811 (U) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 0.999 (C) |
| `beta_bounded` | 300 | 50,000 | 0.0250 | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 0.812 (U) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) |
| `beta_bounded` | 1000 | 10,000 | 0.0050 | 0.999 (C) | 1.000 (C) | 1.000 (C) | 0.999 (C) | 0.813 (U) | 1.000 (C) | 0.998 (C) | 1.000 (C) | 0.993 (C) |
| `beta_bounded` | 1000 | 50,000 | 0.0250 | 1.000 (C) | 1.000 (C) | 1.000 (C) | 1.000 (C) | 0.810 (U) | 1.000 (C) | 0.999 (C) | 1.000 (C) | 1.000 (C) |
| `exp` | 100 | 10,000 | 0.0050 | 0.846 (U) | 0.953 (C) | 0.951 (C) | 0.898 (U) | 0.755 (U) | 0.952 (C) | 0.999 (C) | 0.000 (U) | 0.740 (U) |
| `exp` | 100 | 50,000 | 0.0250 | 0.874 (U) | 0.959 (C) | 0.960 (C) | 0.921 (I) | 0.762 (U) | 0.961 (C) | 1.000 (C) | 0.000 (U) | 0.774 (U) |
| `exp` | 300 | 10,000 | 0.0050 | 0.828 (U) | 0.952 (C) | 0.953 (C) | 0.891 (U) | 0.800 (U) | 0.954 (C) | 0.997 (C) | 0.000 (U) | 0.729 (U) |
| `exp` | 300 | 50,000 | 0.0250 | 0.851 (U) | 0.954 (C) | 0.954 (C) | 0.905 (U) | 0.804 (U) | 0.954 (C) | 0.999 (C) | 0.000 (U) | 0.747 (U) |
| `exp` | 1000 | 10,000 | 0.0050 | 0.810 (U) | 0.953 (C) | 0.955 (C) | 0.874 (U) | 0.861 (U) | 0.957 (C) | 0.975 (C) | 0.000 (U) | 0.721 (U) |
| `exp` | 1000 | 50,000 | 0.0250 | 0.851 (U) | 0.959 (C) | 0.958 (C) | 0.903 (U) | 0.879 (U) | 0.960 (C) | 0.980 (C) | 0.000 (U) | 0.755 (U) |
| `mixture_occupancy` | 100 | 10,000 | 0.0050 | 0.555 (U) | 0.787 (U) | 0.788 (U) | 0.647 (U) | 0.714 (U) | 0.792 (U) | 0.995 (C) | 0.000 (U) | 0.444 (U) |
| `mixture_occupancy` | 100 | 50,000 | 0.0250 | 0.646 (U) | 0.834 (U) | 0.824 (U) | 0.721 (U) | 0.762 (U) | 0.827 (U) | 0.999 (C) | 0.000 (U) | 0.518 (U) |
| `mixture_occupancy` | 300 | 10,000 | 0.0050 | 0.643 (U) | 0.832 (U) | 0.825 (U) | 0.700 (U) | 0.825 (U) | 0.828 (U) | 0.985 (C) | 0.000 (U) | 0.560 (U) |
| `mixture_occupancy` | 300 | 50,000 | 0.0250 | 0.713 (U) | 0.856 (U) | 0.850 (U) | 0.761 (U) | 0.840 (U) | 0.853 (U) | 0.997 (C) | 0.000 (U) | 0.616 (U) |
| `mixture_occupancy` | 1000 | 10,000 | 0.0050 | 0.860 (U) | 0.931 (I) | 0.926 (I) | 0.855 (U) | 0.912 (U) | 0.928 (I) | 0.963 (C) | 0.000 (U) | 0.832 (U) |
| `mixture_occupancy` | 1000 | 50,000 | 0.0250 | 0.879 (U) | 0.942 (C) | 0.939 (I) | 0.891 (U) | 0.942 (C) | 0.941 (I) | 0.979 (C) | 0.000 (U) | 0.850 (U) |
| `normal` | 100 | 10,000 | 0.0050 | 0.974 (C) | 0.995 (C) | 0.995 (C) | 0.987 (C) | 0.721 (U) | 0.995 (C) | 1.000 (C) | 0.946 (C) | 0.920 (U) |
| `normal` | 100 | 50,000 | 0.0250 | 0.987 (C) | 0.997 (C) | 0.997 (C) | 0.993 (C) | 0.709 (U) | 0.997 (C) | 1.000 (C) | 0.943 (I) | 0.951 (C) |
| `normal` | 300 | 10,000 | 0.0050 | 0.941 (I) | 0.989 (C) | 0.989 (C) | 0.970 (C) | 0.772 (U) | 0.989 (C) | 1.000 (C) | 0.951 (C) | 0.870 (U) |
| `normal` | 300 | 50,000 | 0.0250 | 0.966 (C) | 0.993 (C) | 0.994 (C) | 0.984 (C) | 0.768 (U) | 0.995 (C) | 1.000 (C) | 0.953 (C) | 0.908 (U) |
| `normal` | 1000 | 10,000 | 0.0050 | 0.878 (U) | 0.980 (C) | 0.983 (C) | 0.937 (I) | 0.818 (U) | 0.983 (C) | 0.979 (C) | 0.953 (C) | 0.788 (U) |
| `normal` | 1000 | 50,000 | 0.0250 | 0.924 (I) | 0.983 (C) | 0.984 (C) | 0.957 (C) | 0.825 (U) | 0.984 (C) | 0.978 (C) | 0.959 (C) | 0.848 (U) |

## 7. Caveats and What Is Not Claimed

- **Sampler caveat:** Scores $p(x)$ are exact probabilities under the full temperature-1 softmax ($D_{\text{LLM}}$), matching Jones et al. and Schwarzer & Niekum. Qwen3's shipped `generation_config.json` uses temperature 0.6, `top_k = 20`, and `top_p = 0.95`, under which any token outside the top 20 has exact probability 0. These scores therefore measure an unshipped sampler.
- **Not claimed:**
  - Results cover a single small open model (`Qwen/Qwen3-0.6B`), not larger Qwen3 sizes or frontier models such as Claude.
  - Targets T1–T3 are benign prefix / first-token proxies, not harmful-content generation or multi-turn elicitation anywhere in a reply.
  - Evaluation and deployment draws are strictly i.i.d. from a fixed deduplicated WildChat pool (no distribution shift or adversarial adaptation).

## 8. Data and Model Attribution

- **Prompt pool:** `allenai/WildChat-4.8M` (Zhao et al., 2024), licensed under **ODC-BY**. Zero raw prompt text is committed to this repository; only aggregate metadata (`data/manifest.json`) and derived numeric coverage summaries (`results/study.csv`, `results/REPORT.md`) are stored.
- **Model:** `Qwen/Qwen3-0.6B` (pinned commit `c1899de289a04d12100db370d81485cdf75e47ca`), licensed under **Apache-2.0**.
