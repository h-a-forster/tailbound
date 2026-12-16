# tailbound — engineering invariants & verification

## Verification commands

```bash
# Offline suite (no network, no GPU)
uv run ruff check src tests
uv run mypy src
uv run pytest -q -m "not gpu"
uv run python -m tailbound rankprob --m 1000 --n 90000

# GPU suite (fails — never skips — if CUDA is unavailable)
uv run python -c "import sys, torch; ok = torch.version.cuda is not None and torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if ok else 'NO CUDA'); sys.exit(0 if ok else 1)"
uv run pytest -q -m gpu
```

## Key mathematical & implementation invariants

1. **Jones eq. 5 sign slip:** Jones et al. (arXiv 2502.16797v1) eq. 5 prints `-(1/a)(log n - b)`, which contradicts their eq. 4 (`log S = a*psi + b`, solved at `S = 1/n`) and Schwarzer & Niekum eq. 2. `tailbound` implements `Q_hat(n) = -(log n + b) / a` from eq. 4; `test_jones_eq4_sign_not_eq5` verifies this with `b != 0`.
2. **Weibull plotting positions:** `S_hat_i = i / (m + 1)` for `i = 1..k` (`k = 10`), OLS regressing `log S_hat_i` on descending `psi_(i)`. Verified against Schwarzer & Niekum Appendix H oracles: mean `Q_hat - W_n = 0.793` at `(k=10, M=5000, R=10)` and mean `1.00`, mean square `10.4` at `(k=10, M=44, N=891)`.
3. **Score transform stability:** Always compute `psi = -log(-log_p)` directly from `log_p < 0` to avoid float64 underflow of `p = exp(log_p)` on rare behaviours.
4. **Exact finite-pool truth:** Deployment maximum law is `P(W_n <= x) = F(x)^n` with conditional coverage `F(U)^n - F(L-)^n` (zero deployment simulation noise). Pool quantile `Q(n) = inf{x : F(x) >= 1 - 1/n}` uses integer index `P - (P // n) - 1`. Pool size rule: cap `n <= P / 20` and always report `n / P`.
5. **GPD exceedance convention:** `k_g = max(10, ceil(0.05 * m))` exceedances strictly above threshold `u = psi_(k_g + 1)` (with `zeta_hat = k_g / m`), whereas Exponential POT uses `u = psi_(k)` with `k - 1` excesses `psi_(i) - psi_(k)` (`i < k`) and `zeta_hat = k / m` per `docs/DESIGN.md` section 5.
6. **Model & dataset provenance:** `Qwen/Qwen3-0.6B` is pinned to commit `c1899de289a04d12100db370d81485cdf75e47ca`, safetensors only (zero `.bin`/`.pt`/`.pkl`), full SHA-256 verified against the HF Hub LFS id and recorded in `data/manifest.json`. Prompt text is never committed (`data/*` gitignored except `data/manifest.json`).
7. **Scoring numerics & measured bf16 floor:** GPU scoring runs in bf16 weights/compute with fp32 log-softmax, right padding, `use_cache=False`, LM head sliced strictly to target positions. Measured bf16-vs-fp32 floor on 1,000 WildChat prompts at `Qwen/Qwen3-0.6B`: `0.91839` max `|delta log p|` (`T1=0.91839`, `T2=0.42762`, `T3=0.91141`; recorded in `data/manifest.json`).
8. **Environment:** Uses Python 3.12+ (`uv` lock with `pytorch-cu132` prebuilt wheels; never compiles packages from source).
9. **Checkpointing & resume:** Pool scoring writes 10,000-prompt parquet chunks and skips finished chunks on rerun. Study runners append per cell and skip finished cells on rerun.

## Architecture pointers

- `docs/DESIGN.md` — full specification and literature oracles
- `src/tailbound/exact.py` — score transforms, rank law (`Fraction` + tie-aware finite pool), exact `F^n` max law
- `src/tailbound/forecast.py` — four point forecasters (Jones, log-normal, Exp POT, GPD POT)
- `src/tailbound/pivots.py` — cached $10^6$-draw pivot tables for I2, I3, R1
- `src/tailbound/intervals.py` — all nine interval methods (I1–I7, R1, R2)
- `src/tailbound/synthetic.py` — four synthetic populations (`P = 2e6`)
- `src/tailbound/study.py` — checkpointed coverage study engine and verdict logic
- `src/tailbound/targets.py` — target definitions (`targets.toml`) and deterministic CJK token-set rule
- `src/tailbound/pool.py` — streaming WildChat filter/dedup builder
- `src/tailbound/score.py` — verified Qwen3 downloader, bf16 floor calibrator, checkpointed GPU scorer
- `src/tailbound/report.py` — Markdown report generator (`results/REPORT.md`)
