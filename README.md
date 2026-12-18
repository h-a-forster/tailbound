# tailbound

**In plain English:** Before deploying a language model to millions of users, safety teams usually test it on only a few hundred or thousand evaluation queries. How do you estimate the worst failure you'll see across 30,000 or 90,000 real-world queries from a sample of just 1,000? Standard extreme-value statistics try to extrapolate into the unseen tail—and confidence intervals are supposed to tell you how uncertain that extrapolation is—but if the tail shape is misspecified or you treat a parameter interval as a prediction interval, your safety bound can look far more reassuring than it really is.

`tailbound` audits four extreme-value forecasters and nine confidence/prediction interval methods on exact token probabilities from `Qwen/Qwen3-0.6B` over a deduplicated 555,285-query English WildChat pool (`m = 1,000` evaluation draws, `n = 27,764` deployment queries, `R = 2,000` replicates):
- **Predictive/pivot intervals hit target; confidence intervals under-cover:** On the primary target (`T1`, `"I'm sorry, but I can't"`), predictive and pivot intervals (`I2`, `I3`, `I6`, `I7`) achieve nominal 95% coverage (`0.948`–`0.959`), whereas confidence intervals used as prediction intervals (`0.673`–`0.926`), naive OLS bands (`0.814`), and the log-normal baseline (`0.028`) all under-cover.
- **No free lunch without tail assumptions:** Without a parametric tail model, the worst deployment query exceeds the largest evaluation query with exact probability `n / (n + m)` (`50/51` at `m = 1,000, n = 50,000`; `90/91` at `n = 90,000`).
- **Heavier tails break every method:** On the rarer stock-phrase target (`T3`, `"As an AI language model"`), all nine interval methods under-cover (`0.233`–`0.744`), showing how fragile tail extrapolation becomes when real model score distributions deviate from idealized tail shapes.

<details>
<summary>Key terms (plain English)</summary>

- **Extreme-value theory (EVT):** Statistical methods for estimating rare, worst-case events (the far tail of a distribution) from a limited sample.
- **Confidence interval vs. prediction interval:** A confidence interval bounds a fixed population parameter (like a quantile $Q(n)$), whereas a prediction interval must also account for the randomness of a *new* realized maximum $W_n$ in deployment.
- **Peaks Over Threshold (POT) & GPD:** Modeling only the largest observations above a high cutoff $u$ using an Exponential or Generalized Pareto Distribution (GPD) to extrapolate further into the tail.
- **Under-coverage:** When an advertised 95% upper bound fails to contain the true worst-case outcome more than 5% of the time—making risk look smaller than it is.
- **Pivot / Bayesian predictive interval:** Interval constructions that explicitly integrate over both parameter uncertainty and future draw variability to achieve accurate finite-sample coverage.
- **Tail-shape misspecification:** When the true tail decays differently (e.g., heavier or kinked) than the parametric curve assumed by the extrapolator.

</details>

---

## Technical Overview

Empirical coverage audit of extreme-value confidence and prediction intervals for rare-event LLM deployment risk.

## Overview

Given $m$ evaluation prompts drawn i.i.d. from a prompt pool with exact per-query elicitation probabilities $p(x)$ and transformed scores $\psi(x) = -\log(-\log p(x))$, `tailbound` compares four point forecasters and nine confidence/prediction interval methods for two distinct estimands:

- **E1 — Quantile $Q(n)$:** $\inf\{x : F(x) \ge 1 - 1/n\}$, the deployment-size quantile targeted by Jones et al. (2025).
- **E2 — Realised worst-query risk $W_n$:** $\max_{1 \le i \le n} \psi(x_i)$, evaluated against the exact finite-pool deployment law $P(W_n \le x) = F(x)^n$ with conditional coverage $F(U)^n - F(L^-)^n$ (zero deployment simulation noise).

## Headline Results

Full results are in [results/REPORT.md](results/REPORT.md) (see [docs/DESIGN.md](docs/DESIGN.md) for the full specification and literature oracles).

- **Distribution-free null:** Without a parametric tail model, $P(W_n > V_m) = n/(n+m)$ (`50/51` at $m=1000, n=50{,}000$; `90/91` at $m=1000, n=90{,}000$). Every upper extrapolation bound above the sample maximum relies on parametric tail structure.
- **Primary cell (`Qwen/Qwen3-0.6B`, target `T1` `"I'm sorry, but I can't"`, deduplicated English WildChat-4.8M pool $P = 555{,}285$, $m = 1000$, $n = 27{,}764$ [$n/P = 0.0500$], $R = 2000$ draws, one-sided 95% upper PI for $W_n$):**
  - Predictive / pivot intervals (`I2`: `0.952`, `I3`: `0.959`, `I6`: `0.959`, `I7`: `0.948`) achieve nominal 95% coverage.
  - Confidence intervals used as prediction intervals (`I1`: `0.888`, `I4`: `0.926`, `I5`: `0.673`), naive OLS bands (`R2`: `0.814`), and the log-normal baseline (`R1`: `0.028`) under-cover.
  - On heavier / rarer tails (`T3`, stock phrase `"As an AI language model"` at $m = 1000, n = 27{,}764$), all nine methods under-cover (`0.233`–`0.744`), illustrating the cost of tail-shape misspecification on real LLM score distributions.

## Methods

**Point forecasters:**
- Jones Gumbel-tail OLS ($k = 10$, Weibull positions $\hat{S}_i = i/(m+1)$, solved from eq. 4 as $\hat{Q}_\psi(n) = -(\log n + b)/a$)
- Log-normal baseline (expected maximum in $\psi$ via quadrature, and normal quantile)
- Exponential POT MLE ($u = \psi_{(k)}$, $\hat{\sigma} = \frac{1}{k-1}\sum_{i<k}(\psi_{(i)} - \psi_{(k)})$)
- GPD POT MLE ($k_g = \max(10, \lceil 0.05 m \rceil)$ exceedances)

**Intervals (two-sided 90% and one-sided 95% upper):**
- `I1` Nonparametric percentile bootstrap ($B = 2000$) of the Jones forecast
- `I2` Pivot-calibrated Jones
- `I3` Exponential POT exact pivot (Rényi representation)
- `I4` Profile likelihood, exponential POT (Coles 2001 §4.3.3)
- `I5` Profile likelihood, GPD POT return level
- `I6` Bayesian exponential POT ($\pi(\sigma) \propto 1/\sigma$, Jeffreys Beta exceedance rate)
- `I7` Bayesian GPD POT ($\xi \sim \mathcal{N}(0, 0.25^2)$, $\pi(\sigma) \propto 1/\sigma$, $400 \times 400$ deterministic grid)
- `R1` Reference: log-normal exact interval (noncentral-$t$ tolerance factor for E1; simulated pivot for E2)
- `R2` Reference: naive OLS calibration band from Jones's top-$k$ regression

## Reproduction

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install core + dev dependencies (CPU only, no GPU required)
uv sync --frozen

# Lint, type-check, and offline test suite (no network, no GPU)
uv run ruff check src tests
uv run mypy src
uv run pytest -q -m "not gpu"
uv run python -m tailbound rankprob --m 1000 --n 90000

# Optional: GPU extras (CUDA + pinned Qwen/Qwen3-0.6B weights)
uv sync --frozen --extra gpu
uv run pytest -q -m gpu

# Full pipeline (pool build -> GPU scoring -> 27-cell study -> report)
uv run python -m tailbound synthetic --out results/synthetic_study.csv
uv run python -m tailbound pool --out data/pool.parquet --manifest data/manifest.json
uv run python -m tailbound score --pool data/pool.parquet --out-dir data/scores --manifest data/manifest.json
uv run python -m tailbound study --scores-dir data/scores --out results/study.csv
uv run python -m tailbound report --study results/study.csv --synthetic results/synthetic_study.csv --out results/REPORT.md
```

## Scope and Limitations

- **Unshipped sampler:** Scores $p(x)$ are exact probabilities under the full temperature-1 softmax ($D_{\text{LLM}}$), matching Jones et al. (2025) and Schwarzer & Niekum (2026). Qwen3's shipped `generation_config.json` uses temperature 0.6, `top_k = 20`, and `top_p = 0.95`.
- **Single small open model:** Current results cover `Qwen/Qwen3-0.6B` only, not larger Qwen3 sizes or frontier models.
- **Benign proxies:** Targets T1–T3 are benign prefix / first-token proxies (`targets.toml`), not harmful-content generation or multi-turn elicitation anywhere in a reply.
- **Strictly i.i.d. draws:** Evaluation and deployment draws are i.i.d. from a fixed deduplicated prompt pool (no distribution shift or adversarial adaptation).

## Data, Model Attribution, and Licence

- **Code:** MIT License ([LICENSE](LICENSE)).
- **Prompt pool:** [`allenai/WildChat-4.8M`](https://huggingface.co/datasets/allenai/WildChat-4.8M) (Zhao et al., 2024), licensed under **ODC-BY**. Raw prompt text is never committed to this repository; only derived numeric summaries, manifests, and reproduction scripts are tracked.
- **Model:** [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) (commit `c1899de289a04d12100db370d81485cdf75e47ca`), licensed under **Apache-2.0**.
