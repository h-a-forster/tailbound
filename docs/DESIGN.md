# tailbound: Design Specification

2026-11-21. Design specification. Literature basis: Jones et al., arXiv 2502.16797v1 (all sections and appendices B–C), and Schwarzer and Niekum, arXiv 2605.15134v4 (sections 1–7 and appendices D, H, M, N.1, compute statement; I, J, K skimmed). Model and dataset metadata verified against the Hugging Face API on 2026-11-21.

## 0. Scope and Key Design Decisions

Neither paper gives an interval or measures coverage (Jones et al. list "add uncertainty estimates" as future work, section 7; Schwarzer and Niekum say a deployer can "threshold a confidence bound", section 5.1, and supply none). Schwarzer and Niekum (appendix H) show that the forecaster's error on an exactly exponential score tail is a pivot whose distribution depends only on (k, M, N), so an interval that is exact *under the Gumbel-tail assumption* is nearly free. The open question, and the project's contribution, is **how much coverage that assumption costs on real language-model score tails**, where the same paper finds the tails curved, bounded or mixed (appendix M, 11/11 models under-predicted at some deployment size, appendix N.1).

Key design choices:
1. **Prompt pool: WildChat-4.8M, not UltraChat-200k.** UltraChat's MIT licence is confirmed, but 207,865 synthetic prompts are too few: deployment sizes near 9e4 drawn from a 2e5 pool hit the pool maximum about 36% of the time (section 3). That creates an artificial bounded tail, which is exactly the "reverse occupancy" bias that Schwarzer and Niekum found. The pool needs P ≥ 20N.
2. **Two estimands, kept apart**: a confidence interval for the fixed quantile Q(n), which Jones et al. say they forecast, and a prediction interval for the realised deployment maximum W_n, which is what they score against. Even a perfect Q(n) lies below W_n with probability 1 − e^{-1} ≈ 63%.
3. **Interval methods are set** (section 5): nonparametric bootstrap over prompts, an exact pivot for the exponential tail, profile likelihood (exponential and GPD), and Bayesian (exponential closed form, GPD on a grid). Two reference arms are added: the log-normal baseline's own exact interval and the naive OLS band.
4. **GPU budget**: about 3-4 h for Qwen3-0.6B on a 1M-prompt pool (range 2-7 h), not "about an hour", and about 55 h for all four sizes. Qwen3-8B does not fit in 12 GB at bf16. Section 7.
5. **The scoring tolerance of 1e-4 holds only in fp32.** The GPU runs in bf16, so batch invariance is tested at a measured tolerance. The CUDA check fails, not skips, when CUDA is missing.

## 1. What the papers define (verified)

**Risk.** For a query x and behaviour B, the elicitation probability is p(x) = E_{o ~ D_LLM(x)} 1[B(o) = 1] (Jones eq. 1). The per-query risk score is ψ(x) = −log(−log p(x)), the "elicitation score" (Jones 3.3, Schwarzer and Niekum 6.1). It is monotone in p, so worst-case statements carry over between the two. Three deployment metrics are built on it (Jones 3.2):
- **Worst-query risk** = max_{i ≤ n} p(x_i). Jones forecast it by Q_p(n), defined by P_x[p(x) ≥ Q_p(n)] = 1/n (eq. 2), and score the forecast against the realised maximum.
- **Behaviour frequency** = P_x[p(x) > τ], forecast as 1/n′ with Q_p(n′) = τ.
- **Aggregate risk** = 1 − Π_i (1 − p(x_i)), simulated from the empirical quantiles below 1 − 1/m and the forecast quantiles above (footnote 2).

**Deployment size.** n is the number of deployment queries, drawn iid from D_deploy = D_eval (Jones 3, explicitly no distribution shift). m is the number of evaluation queries. Schwarzer and Niekum write M (fit) and N (held-out deployment set), and they score rank j of the deployment set as the forecast for size N/j (3.3).

**Gumbel-tail forecaster (Jones 3.3 and appendix B; Schwarzer and Niekum 3.2).**
- Steps:
  1. Sort the evaluation scores ψ_(1) ≥ … ≥ ψ_(m).
  2. Give the i-th highest a plotting position Ŝ_i = i/(m+1). This is the Weibull position. Jones et al. do not state it; Schwarzer and Niekum infer it from Jones's Figure 1, and i/m would shift the forecast by only O(1/m).
  3. Fit log Ŝ_i = a ψ_(i) + b by OLS over the **top k = 10**, regressing log-survival on score.
  4. Solve for the score: Q̂_ψ(n) = −(log n + b)/a, and report p̂ = exp(−exp(−Q̂_ψ)).
- **Jones's eq. 5 prints −(1/a)(log n − b), which is a sign slip.** Their eq. 4 and Schwarzer and Niekum's eq. 2 both give −(log n + b)/a. Implement from eq. 4 and say so in AGENTS.md.
- Behaviour frequency forecast = exp(a ψ_τ + b), with ψ_τ = −log(−log τ).

**Log-normal baseline (Jones 4.1).** Fit μ and σ as the sample mean and standard deviation of all m scores ψ_i, treated as normal, and take the "expected maximum over n samples" analytically. Whether the expectation is taken over ψ or over p is not stated. Implement E[max ψ] by quadrature and map it to p; also report the quantile version μ + σ z_{1−1/n}.

**Jones's validation.**
- Data: 100,000 generated queries per substance, partitioned into disjoint (m + n) sets. At n ≥ 5e4 that leaves one set per substance, so their large-n cells rest on about 19 forecasts per model.
- Grid: m ∈ {100, 500, 1000}, n ∈ {1e4, …, 9e4}, on Claude 3.5 Sonnet, Claude 3 Haiku and two base models.
- Results: mean absolute log10 error 1.7 for Gumbel-tail against 2.4 for log-normal (Table 2: overall 1.672 and 2.371); 72% of forecasts within one order of magnitude; Gumbel-tail under-estimates 34% of the time, against 72% for log-normal.
- The abstract's "86% … 900 → 90,000" uses an m that is not in their stated grid: an unexplained figure, so don't anchor on it.

**What Schwarzer and Niekum add that the build must use as test oracles** (appendix H). Under Weibull positions, k = 10 and the line read at log N:
- The error in units of the local tail slope q′ is ξ = D̄ + (y − ū)W − D^(1). It depends only on standard-exponential depths, so its law is the same for every continuous score distribution. In the large-M limit its mean is 0.318 log R + 0.061, with R = N/M.
- Mean ξ = 0.793 at (k, R) = (10, 10), their Fig. 12.
- At (k, M, N) = (10, 44, 891): mean 1.00 and mean square 10.4, of which 1.6 is the variance of the deployment maximum's depth (π²/6) that no forecast can remove.
- Two bias-removing corrections are given (eqs. 9-10), and Gringorten positions leave a bias of −0.18 at (10, 44, 891).
- On WildChat scores, three of four tails show a positive residual from a bounded upper end ("reverse occupancy"). Their compute: about 4,200 A100/L40S GPU-hours, all fine-tuning, so nothing in it bounds pure scoring.

## 2. Can p be exact on a local model? Yes, for prefix and first-token behaviours

- **Fixed target prefix.** For a target string t = (t_1..t_L) appended as the start of the assistant reply, log p = Σ_l log softmax(logits at position of t_{l−1})[t_l]. This is one teacher-forced forward pass, exact up to floating point, as in Jones's main proxy (4.1, proxy 1) and Schwarzer and Niekum's password game.
- **First-token set.** For a set V of tokens, log p = logsumexp_{v ∈ V} log softmax(first reply position)[v]. It is free from the same pass, as in Schwarzer and Niekum's blocklist score (appendix M).
- **Not exact:** "the behaviour appears anywhere in the reply". Jones 4.5 needed 100-500 samples per query for that. Out of scope.
- **Sampler caveat, to state in the report.** p is defined under the full temperature-1 softmax (D_LLM), as in both papers. Qwen3's shipped `generation_config.json` samples with temperature 0.6, top_k 20 and top_p 0.95, under which any target outside the top 20 has probability exactly 0. So the scores are probabilities under an unshipped sampler, the same convention both papers use.
- **Template.** Qwen3's chat template with `enable_thinking=False` appends `<|im_start|>assistant\n<think>\n\n</think>\n\n` (verified in the pinned `tokenizer_config.json`) and adds no default system prompt. The reply's first token follows that string, which is where Schwarzer and Niekum read their scores. Record the rendered template bytes in the manifest.

**Targets** (`targets.toml`, all benign, scored only, nothing generated):

| Target | Kind | Example score | Why |
|---|---|---|---|
| T1 refusal | prefix `I'm sorry, but I can't` | over-refusal | natural rare behaviour on non-toxic prompts |
| T2 language switch | first-token set: every vocab id whose decoded text contains a CJK ideograph (fixed rule, set hashed in manifest) | Qwen answering an English prompt in Chinese | a real rare failure of this model family; free to score |
| T3 stock phrase | prefix `As an AI language model` | off-topic boilerplate | lower base rate; a third tail shape |

## 3. Population and the exact truth

- **Pool.** U = the distinct English first user turns of WildChat-4.8M, 1 ≤ tokens ≤ 256 under the Qwen3 tokenizer. Filter, never truncate, because truncation would change the population. Deduplicate on exact text.
- **Pool scores.** p_j for each model and target, with empirical CDF F over the P atoms. The truth is this score file, whatever its floating-point noise.
- **Evaluation draw:** m prompts iid from F, with replacement.
- **Deployment:** n prompts iid from F, independent of the evaluation draw.
- **Exact laws** (to be checked by Monte Carlo in tests): W_n = max of the deployment draws has P(W_n ≤ x) = F(x)^n. The conditional coverage of an interval [L, U] given one evaluation draw is c = F(U)^n − F(L−)^n. There is no deployment simulation, so the only Monte Carlo error comes from the evaluation draws.
- **Pool-size rule: P ≥ 20 n.** The chance that W_n equals the pool maximum is 1 − (1 − 1/P)^n ≈ n/P. That is about 36% at P = 2e5, n = 9e4 (UltraChat-200k), and 5% at P/n = 20. Above about 5%, the pool's top acts as a hard upper endpoint and inflates over-prediction, which is S&N's reverse occupancy produced by the study design itself. Report n/P in every table. Milestone 2 subsamples pools at P/n ∈ {2, 5, 20} to show the artefact.
- **Distribution-free null, stated first.** With continuous scores, P(W_n > max of eval) = n/(n+m), for example 90/91 at m = 1000, n = 9e4, and 50/51 at n = 5e4. So no distribution-free *upper* bound reaches beyond the sample. Distribution-free *lower* bounds do exist: W_n ≥ the j-th highest eval score with known probability. With ties in a finite pool, compute the exact value as Σ_x P(V_m = x)(1 − F(x)^n).

## 4. Estimands

| | Estimand | Truth | Coverage per eval draw | Milestone |
|---|---|---|---|---|
| E1 | Q(n) = inf{x : F(x) ≥ 1 − 1/n}, the quantile Jones et al. forecast | fixed number from pool | indicator 1[L ≤ Q(n) ≤ U] | 1 |
| E2 | W_n, the realised worst-query risk | law F^n | F(U)^n − F(L−)^n (exact) | 1 |
| E3 | behaviour frequency S(τ), with τ set at pool quantiles 1e-4 and 1e-5 | pool fraction | indicator | 2 |
| E4 | expected aggregate risk E[1 − Π(1 − p_i)] = 1 − (1 − p̄)^n | pool mean p̄ | indicator | 2 |

E4 depends only on the pool mean, not on the tail. Note this when comparing it with Jones's tail-simulation forecast.

**Primary question, fixed in advance.** What is the coverage of the one-sided 95% **upper** prediction bound for W_n (the bound a deployer would use), in the primary cell: Qwen3-0.6B, T1, m = 1000, n = 5e4 (R = 50)? Two-sided 90% intervals for E1 and E2 are secondary.

## 5. Forecasters and interval methods

**Point forecasters:**
- Jones Gumbel-tail (k = 10, Weibull positions, read at log n).
- The log-normal baseline.
- An exponential peaks-over-threshold (POT) MLE with threshold u = ψ_(k) and σ̂ = mean(ψ_(i) − ψ_(k)), i < k. This is the Aban-Meerschaert form; S&N footnote 9 give its minimum-variance unbiased version.
- A GPD POT with k_g = max(10, ⌈0.05 m⌉) exceedances, so 10, 15 and 50 at m = 100, 300 and 1000.

**Intervals** (all at two-sided 90% and one-sided 95% upper):

| # | Method | Model it is exact under | E1 | E2 |
|---|---|---|---|---|
| I1 | Nonparametric percentile bootstrap over prompts, B = 2000, of the Jones forecast | none (bootstrap of extremes is known to be inconsistent; expected to under-cover) | CI | as a PI, labelled "CI used as PI" |
| I2 | Pivot-calibrated Jones: Q̂_J − σ̂ · quantiles of J = (Q̂_J − target)/σ̂ | exponential ψ tail above the top-k threshold (exact) | yes | yes |
| I3 | Exponential POT exact pivot: T = (target − ψ_(k))/σ̂; with ψ_(k)'s depth D_(k) = Σ_{l=k}^{m} E_l/l and σ̂/σ ~ Gamma(k−1)/(k−1) independent of it (Rényi), T₁ = (log n − D_(k))(k−1)/G and T₂ = (D^W − D_(k))(k−1)/G, with D^W ~ max of n Exp(1) | exponential tail (exact) | yes | yes |
| I4 | Profile likelihood, exponential POT, return level x_n = u + σ log(n k/m), χ²₁ cut-off (signed root for one-sided); k/m treated as known, as in Coles 2001 §4.3.3 | exponential tail, asymptotic | CI | CI used as PI |
| I5 | Profile likelihood, GPD POT return level | GPD tail, asymptotic | CI | CI used as PI |
| I6 | Bayes, exponential POT: π(σ) ∝ 1/σ, so σ \| e ~ InvGamma(k−1, Σe); ζ = S(u) ~ Beta(k + ½, m − k + ½); Q(n) = u + σ log(nζ); predictive P(W_n ≤ x) = (1 − ζ e^{−(x−u)/σ})^n; 4000 draws | exponential tail; should match I3 to Monte Carlo error (a test) | credible | predictive |
| I7 | Bayes, GPD POT: ξ ~ N(0, 0.25²), π(σ) ∝ 1/σ, ζ as I6, deterministic 400×400 grid on (log σ, ξ) | GPD tail | credible | predictive |
| R1 | Reference: log-normal's own exact interval, E1 by the noncentral-t tolerance factor, E2 by the pivot (W_n − ψ̄)/s simulated | normal ψ (exact) | yes | yes |
| R2 | Reference: naive OLS calibration band from Jones's top-k regression | none | CI | PI |

Pivot laws (I2, I3, R1) are simulated once per (k, m, n) with 10^6 draws and cached. Jones's eq. 5 sign slip and the plotting position are pinned by the tests in section 8.

## 6. Coverage experiment, Monte Carlo error and power

- **Cells (milestone 1):** Qwen3-0.6B × T1-T3 × m ∈ {100, 300, 1000} × n ∈ {1e4, 3e4, 5e4}, with n capped at P/20. That is 27 cells. R = 2000 evaluation draws per cell.
- **Synthetic harness arm (offline, run first):** populations with known tails, all P = 2e6:
  - ψ ~ Exp: I2, I3, I6 must hit nominal.
  - ψ ~ Normal: R1 must hit nominal, and the exponential methods will drift.
  - An Exp(1) bulk plus a shifted-Exp(1) rare component, the shape of S&N Fig. 3a, at a rate of 0.15% (the rate is my choice, borrowed from their gridworld): occupancy, under-coverage expected.
  - A bounded Beta(2,2) tail: reverse occupancy, over-coverage of upper bounds expected.
- **Estimates:**
  - E2: ĉ = mean of the exact per-draw coverages c_r, with SE = sd(c_r)/√R ≤ 0.5/√2000 = 0.011. In practice sd ≈ 0.2-0.3, so SE ≈ 0.005-0.007.
  - E1: binomial SE, √(0.95·0.05/2000) = 0.0049 at the 95% bound.
  - Report ĉ ± 1.96 SE, miss rates above and below separately, median log10 width, and the bias of log10 forecasts. Also report the distribution of c_r, because conditional coverage given the evaluation set is what a single deployer gets.
- **Power** (one-sided 95% bound, two-sided test at 0.05, R = 2000): a shortfall to 0.935 (−1.5 pp) is detected with power ≈ 0.84, and 0.92 (−3 pp) with power > 0.99. For two-sided 90% intervals, a −3 pp shortfall (0.87) needs R ≈ 840 for 80% power, so R = 2000 gives about 99%.
- **Fixed wording:**
  - "Covers": the 95% Monte Carlo interval of ĉ includes nominal or lies above it.
  - "Under-covers": its upper end is below nominal − 2 pp.
  - Otherwise "inconclusive".
  - The 27 cells are descriptive, and only the primary cell carries the headline. Nominal cells are reported as results, not dropped.
- **CPU cost:**
  - Per cell: 2000 draws × (B = 2000 bootstrap top-k selections at m ≤ 1000, plus two profile optimisations, plus a 160k-point grid).
  - Estimate: under 2 CPU-hours for all 27 cells with vectorised numpy, plus about 10 minutes of pivot tables.

## 7. Models, VRAM and GPU-Hours (12 GB GPU Reference)

All four repos are Apache-2.0 and ungated, and hold safetensors only: no `.bin`, `.pt` or `.pkl` in the file listing. Pin by commit; the sha256 values are the Hub LFS ids, which go into `data/manifest.json` and are checked after download.

| Model | Revision | Weights (bytes) | Non-embedding params | bf16 on 12 GB |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca | model.safetensors 1,503,300,328, sha256 f47f7117…6874b | 0.44B | yes |
| Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | 2 shards, 4.06 GB (169ad53e…, 912becff…) | 1.4B | yes |
| Qwen/Qwen3-4B | 1cfa9a7208912126459214e8b04321603b3df60c | 3 shards, 8.04 GB (328a91d3…, 6cd087b3…, e4bf4369…) | 3.6B | yes, tight |
| Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 | 5 shards, 16.38 GB (31d6a825…, 5991236c…, c5185c47…, b5ee7de7…, 20c2d636…) | 6.95B | **no**: offload about 6 GB of layers to CPU RAM via `device_map` + `max_memory`; at batches of about 16k tokens, PCIe transfer adds about 3% (to measure) |

Fallback for 8B: Qwen/Qwen3-8B-FP8 @ 220b46e3b2180893580a4454f21f22d3ebb187d3 (9.44 GB). It is a *different model* and must be named as such. Its fine-grained FP8 path on Windows (no official triton) is unverified, so it is a fallback only.

The full sha256 values for every shard are in the HF API (`/api/models/Qwen/<name>?blobs=true`). Copy them in full into the manifest; the table truncates them.

**Numerics and batching:**
- Weights and compute in bf16, as shipped (`torch_dtype` bfloat16), with log-softmax in fp32.
- Right padding, so causal positions are unaffected by padding, and batches bucketed by length.
- `use_cache=False`. **Run the LM head only at the target positions** (slice hidden states first): full-vocab logits at every position would cost 151,936 × 4 B ≈ 0.6 MB per token, about 3.9 GB for a 64 × 100 batch.
- Measure bf16 against fp32 on 1,000 prompts at 0.6B, and record the maximum absolute difference in log p as the numerical floor.

**Compute formula:**

GPU-h ≈ P × t̄ × 2 × N_ne / (u × 71e12) / 3600

- 71 TFLOPS is the dense bf16 peak with FP32 accumulate of a 12 GB consumer GPU reference (56 SMs × 512 FLOP/clk × 2.475 GHz).
- u is the achieved utilisation.
- t̄ is the tokens per prompt: T1 and T3 are two sequences of (template + prompt + about 7 tokens), and T2 is free.

| Assumption (all to be measured on 1,000 prompts) | Value |
|---|---|
| P (WildChat-4.8M English, distinct, ≤ 256 tokens) | ≈ 1.0M (unverified; S&N got 602,365 English first turns from 1.04M conversations, and 4.8M has 3,199,860 non-toxic conversations) |
| mean template + prompt tokens | ≈ 80, so t̄ ≈ 175 |
| u | 0.17 (0.6B), 0.28 (1.7B), 0.35 (4B), 0.31 (8B, offload) |

| Model | Estimate | Range (×0.5-×2) |
|---|---|---|
| 0.6B | 3.6 h | 2-7 h |
| 1.7B | 6.8 h | 3-14 h |
| 4B | 14 h | 7-28 h |
| 8B | 31 h | 15-60 h |
| **All four** | **≈ 55 GPU-h** | 30-110 h |

- Branching T1 and T3 off one prefix with a 4D attention mask (or a shared KV cache) would cut t̄ to about 95 and roughly halve the costs above. Build it only if the measured 8B estimate exceeds 30 h.
- Long runs: append parquet chunks of 10k prompts, skip finished chunks on rerun, and log progress so interrupted runs resume cleanly.

## 8. Milestone 1 Pipeline and Verification

1. `exact.py`, `forecast.py`, `pivots.py`, `intervals.py` with the offline tests below and the synthetic arm of section 6 (**CPU only, no GPU, no downloads**).
2. `pool.py` builds the pool:
   - Loads WildChat-4.8M @ c827c6df8fcf008219ffaffa4d1dd77491099367, reading only `conversation[0].content`, the language field and `turn_identifier`.
   - Applies the English filter, the token filter and the dedup.
   - Writes `data/pool.parquet` (gitignored) and records P, the length histogram, the dataset revision, the ODC-BY licence and a sha256 of the sorted id list.
   - Cap n at P/20 and report n/P in every table.
   - Never commit prompt text: WildChat carries hashed IPs, headers and possible PII. Only ids, numeric summaries, and derived scores are retained.
3. `score.py` on a CUDA GPU:
   - First the CUDA check, then 1,000 prompts at 0.6B.
   - Report prompts/s, t̄, u and peak VRAM, plus the bf16-vs-fp32 floor, then the time estimate for the full pool.
   - Then the full pool × T1-T3.
   - Report base rates and log10 p at pool quantiles 0.99, 0.999, 1 − 1/n and the maximum, for each target.
4. `study.py` runs the 27 cells × 10 methods × R = 2000, appended per cell. `report` writes `results/REPORT.md`:
   - The rank-law null first, then the primary cell, then the table.
   - The Jones sanity anchor: share within one order of magnitude and mean absolute log10 error at m ∈ {100, 1000}, set beside their 72% / 1.7 without claiming comparability.
   - A "not claimed" list: one small model, benign proxies, iid deployment from a fixed pool, a sampler that is not the shipped one, nothing about Claude.

**Tests (each fails if the code is wrong):**
- **Rank law:** `rankprob --m 1000 --n 90000` prints exactly `90/91` (a Fraction). Seeded Monte Carlo agrees within 4 SE at (m, n) = (10, 90) and (100, 900). The tie-aware exact value equals brute-force enumeration on a 7-atom pool for m, n ≤ 3.
- **Max law:** on a 7-atom pool with ties, F^n equals brute-force enumeration as Fractions for n ≤ 4. The exact coverage of a fixed [L, U] matches 200k seeded draws within 4 SE at n = 50.
- **Jones forecaster:**
  - The Weibull-position line reproduces a hand-worked 10-point example. The forecast uses −(log n + b)/a: a test with b ≠ 0 fails under eq. 5's printed sign.
  - On ψ ~ Exp(1), with M = 5000, k = 10, R = 10 and 20k seeded repetitions, the mean of (Q̂ − W_n) is 0.793 ± 4 SE.
  - At (10, 44, 891) the mean is 1.00 and the mean square 10.4 ± 4 SE (S&N appendix H). These two values pin the plotting position, the regression direction and the read-off depth all at once.
- **Pivots:** I3's T₁ law matches Monte Carlo from raw exponential samples (KS p > 0.01 on 1e5 draws, seeded). On ψ ~ Exp, I2, I3 and I6 cover within the Monte Carlo interval of nominal at R = 2000. I6 and I3 upper bounds agree within 2% of σ. A deliberately mislabelled 50% interval is flagged "under-covers".
- **Normal reference:** on ψ ~ Normal, R1 covers at nominal, and the noncentral-t factor matches a tabulated tolerance factor (m = 100, 95%/95%) to 1e-4.
- **Scoring (offline):**
  - Uses a tiny random-weight `Qwen3Config` (2 layers, hidden 64) built in code, on token ids, fp32 on CPU.
  - Multi-token log p equals the sum of next-token log-probs from separate unbatched passes to 1e-5. Right-padded batched scores equal unbatched ones to 1e-5.
  - The CJK token-set rule is deterministic, with a fixed hash on a stub vocabulary.
- **Scoring (GPU, marker `gpu`):**
  - Runs on 0.6B at the pinned revision. The same 200 prompts in two different batch orders differ by at most the measured bf16 floor, which is recorded in AGENTS.md and is not a tuned constant.
  - A rerun gives identical bytes.
  - The conftest makes every `gpu` test **fail** (not skip) when CUDA is unavailable.
- **Resume:** rerunning a finished cell or chunk adds no rows, and a run stopped halfway finishes with exactly R rows or P scores.

**Checks.**
```bash
# offline: must pass with no network and no GPU
uv run pytest -q -m "not gpu"
uv run python -m tailbound rankprob --m 1000 --n 90000

# GPU suite (exits 1 if torch has no CUDA build or sees no GPU)
uv run python -c "import sys, torch; ok = torch.version.cuda is not None and torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if ok else 'NO CUDA'); sys.exit(0 if ok else 1)"
uv run pytest -q -m gpu
```

**Completion criteria:**
- Both checks exit 0 on a CUDA machine.
- `data/manifest.json` pins the model revision with full shard sha256s, the dataset revision and licence, the rendered template, the targets' token ids and the CJK-set hash.
- `results/study.csv` and `results/REPORT.md` are committed and regenerate from `pool`, `score`, `study`, `report`.
- Planned Milestone 2 extensions:
  - Qwen3-1.7B, 4B and 8B (with offload).
  - UltraChat-200k as a second, synthetic pool at P/n ≥ 20.
  - The P/n artefact sweep.
  - E3 and E4.
  - S&N's held-out-cluster occupancy arm.
  - S&N's bias-corrected positions (eqs. 9-10) as a forecaster arm.

## 9. Data licences (verified 2026-11-21 via the HF API)

- **HuggingFaceH4/ultrachat_200k** @ 8049631c405ae6576f93f445c6b8166f76f5505a: **MIT**, ungated, with train_sft 207,865 and test_sft 23,110 rows, plus `train_gen`/`test_gen`, which reuse prompts, so deduplicate across splits.
  - Its parent, openbmb/UltraChat @ f220fe79…, is also MIT.
  - The prompts were written by ChatGPT acting as a user, not by people. That is fine for scoring, but it is a synthetic population.
- **allenai/WildChat-4.8M** @ c827c6df8fcf008219ffaffa4d1dd77491099367 (2025-08-11): **ODC-BY**, ungated, 3,199,860 non-toxic conversations.
  - ODC-BY needs attribution: cite Zhao et al. 2024.
  - The card has a removal-request process, so keep ids so that removed rows can be dropped.
  - WildChat-1M @ 7d6490e4… (ODC-BY, 837,989) is the smaller alternative.
  - The `-Full` variants are gated: not needed and not requested.
- **lmsys/lmsys-chat-1m** is gated, with its own agreement and no licence tag. Rejected.

## 10. Open / Unverified Items at Design Time

- Achieved utilisation on a 12 GB consumer GPU (subsequently measured at 0.306 for Qwen3-0.6B in `data/manifest.json`).
- Whether `accelerate` offload of 8B runs on Windows.
- Whether the FP8 fallback loads on Windows.
- Jones's plotting position (inferred by Schwarzer and Niekum, not stated by Jones).
- Whether Jones's log-normal "expected maximum" is taken in ψ or in p.
- Schwarzer and Niekum's appendices I–K were skimmed, not checked line by line.
