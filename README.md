![CausalAudit — vintage scientific etching of two garden plots, one lush and one sparse, with watering cans and a magnifying glass (illustration)](docs/assets/hero-illustration.png)

# CausalAudit

### Did the experiment actually work? Two garden plots, one honest measurement.

[▶ Tour the plots interactively](docs/walkthrough.html) · [Results](results/) · [Decision memo](results/decision_memo.md)

![Animated etching — treated plot A grows taller than control plot B while watering cans tilt, a magnifying glass sweeps, and a peeking eye blinks over the fence](docs/assets/scene.svg)

## The two plots, in plain words

Imagine two garden plots. One gets the new fertilizer — the campaign, the feature, the treatment. The other is left alone. At harvest, plot A is taller, and someone declares victory. But was the soil the same? Did half of plot A never actually get watered? Did you keep peeking over the fence every day and stop the moment A looked taller?

Companies run exactly this experiment — A/B tests — and then believe the dashboard. CausalAudit is the audit before the belief: it checks whether the experiment itself can be trusted (randomization, balance, non-compliance, peeking), with **every estimator implemented from scratch** — no causal-inference library doing the thinking — on real public RCT data, including **13,979,592 rows** of Criteo uplift data and 64,000 Hillstrom rows.

## The scoreboard (Criteo visit lift)

| Estimator | Lift (pp) | What it does to the claim |
|---|---:|---|
| ITT (naive) | +1.034 | the dashboard number |
| Lin-adjusted | +0.724 | corrects for pre-existing imbalance |
| Cross-fitted CUPAC | +0.645 | squeezes out predictable variance too |
| IV/LATE (compliers) | +28.70 | the effect on those actually treated |

The honest story is the shrinkage: the more carefully you measure, the smaller — and more believable — the lift becomes. And the peeking trap is quantified, not warned about: checking results repeatedly inflates the false-positive rate to **25.5%**, and always-valid sequential testing (mSPRT) brings it back to **1.5%**. Randomization audit: SRM p = 0.9989 on the 85%/15% split. CUPAC cuts variance by 25.2%; first-stage F = 444,220.

## How the audit is built

1. DuckDB SQL + Python; estimators from scratch (no causalml)
2. SRM / SMD randomization and balance audit
3. ITT, Lin (2013) adjustment, cross-fitted CUPAC
4. Wald/2SLS instrumental variables for one-sided non-compliance
5. Holm + Benjamini–Hochberg multiple-testing control
6. mSPRT always-valid sequential testing (the anti-peeking fence)
7. S/T/X/DR uplift meta-learners with Qini/AUUC evaluation

## Quickstart

Runs locally with Python + DuckDB (or Docker) — $0 on a laptop. Numbers are written by `src/causalaudit/report.py` from the JSON in `results/`.

## Honest limitations

Public datasets only — no proprietary experiment data. At Criteo scale, adjusted estimates shift with tiny imbalances, because at 13.98M rows almost everything is "significant"; that sensitivity is reported, not smoothed over. Hillstrom spend is 99.1% zeros — handled explicitly, not hidden.

## Links

[Results](results/) · [Decision memo](results/decision_memo.md) · [Interactive walkthrough](docs/walkthrough.html)

---
*Hero image is an illustration created for this project, not a screenshot. The animated etching illustrates the documented audit; every number above is from this repo's documented results.*

## Key Measured Results

> Every number below is written programmatically by `src/causalaudit/report.py` from JSON artifacts in [`results/`](results/). None are hand-typed.

### 1. Randomization & Data-Trust Audit (DuckDB SQL + Python)

| Dataset | Rows | SRM Check | Max |SMD| | Key Diagnostic |
|---|---:|---|---|---|
| Criteo Uplift v2.1 | 13,979,592 | PASS (`p = 0.9989`, 85.00% / 15.00%) | 0.0488 (`f3`) | One-sided non-compliance: **3.60%** treated exposed, **0** control exposed |
| Hillstrom 3-arm RCT | 64,000 | PASS (`p = 0.9037`, 1/3 each) | 0.0076 | Spend is **99.10% zeros**, skewness **20.6**, kurtosis **510.9** (`p99 = $0.00`) |

![Covariate balance Love Plot](results/figures/love_plot.png)

### 2. Causal Effect Estimates: ITT vs. IV/LATE on 13.98M Rows (Criteo)

| Outcome | Control | Treatment | ITT Lift (95% CI) | First-Stage F | IV / LATE Complier Lift (95% CI) |
|---|---:|---:|---|---:|---|
| Visit | 3.820% | 4.854% | **+1.034 pp** ([+1.006, +1.063]) | 444,220 | **+28.70 pp** ([+27.91, +29.49]) |
| Conversion | 0.1938% | 0.3089% | **+0.1152 pp** ([+0.1085, +0.1219]) | 444,220 | **+3.20 pp** ([+3.01, +3.38]) |

![ITT vs IV/LATE](results/figures/itt_vs_late.png)

**Honest audit finding — covariate adjustment reveals small arm shifts at large N:**
On a 500,000-row sample (`visit` outcome), unadjusted difference-in-means gives **+0.994 pp** (SE = 0.0774 pp).
- **Lin (2013) regression adjustment:** **+0.724 pp** (SE = 0.0694 pp, **19.7%** variance reduction).
- **Cross-fitted CUPAC (5-fold Ridge, blind to T):** **+0.645 pp** (SE = 0.0670 pp, **25.2%** variance reduction, out-of-fold corr with Y = 0.529).

Why did the adjusted ATE shift down from ~0.99 pp to ~0.64–0.72 pp? Because while every covariate clears the textbook `|SMD| < 0.10` threshold, at `n = 13.98M` even `SMD = -0.0488` (`f3`) is dozens of standard errors from zero — a real-world reminder to inspect absolute **and** statistical balance before trusting naive adjustments.

### 3. Hillstrom 3-Arm RCT: Skewed Revenue & Multiple-Testing Control

| Arm vs Control | Visit Lift (Welch) | Spend Lift (Welch) | Spend 95% Bootstrap CI | Permutation p | `log1p(spend)` p | `p99.9` Winsorized (cap $233.30) p |
|---|---:|---:|---|---:|---:|---:|
| Men's E-Mail | +7.66 pp (`p=1.36e-112`) | +$0.77 (`p=1.16e-07`) | [+$0.48, +$1.05] | 0.0010 | 1.08e-12 | 7.82e-09 |
| Women's E-Mail | +4.52 pp (`p=2.43e-44`) | +$0.42 (`p=1.13e-03`) | [+$0.16, +$0.68] | 0.0030 | 1.38e-04 | 2.78e-04 |

Across 12 subgroup tests (2 arms × 3 channels × 2 outcomes): **11** raw `p < 0.05` rejections, **11** BH-FDR rejections, **10** Holm-Bonferroni rejections.

<details>
<summary>All 12 subgroup tests (raw vs Holm-Bonferroni vs Benjamini-Hochberg)</summary>

| Arm | Channel | Outcome | ATE | Raw p | Holm p | BH q |
|---|---|---|---:|---:|---:|---:|
| Mens E-Mail | Multichannel | visit | +0.0829 | 1.661e-15 | 0 (reject) | 0 (reject) |
| Mens E-Mail | Multichannel | spend | +1.2091 | 0.00379 | 0.01895 (reject) | 0.005684 (reject) |
| Mens E-Mail | Phone | visit | +0.0756 | 5.902e-55 | 0 (reject) | 0 (reject) |
| Mens E-Mail | Phone | spend | +0.5641 | 0.006077 | 0.02431 (reject) | 0.008103 (reject) |
| Mens E-Mail | Web | visit | +0.0756 | 1.596e-46 | 0 (reject) | 0 (reject) |
| Mens E-Mail | Web | spend | +0.8505 | 0.0002363 | 0.001418 (reject) | 0.000405 (reject) |
| Womens E-Mail | Multichannel | visit | +0.0471 | 2.31e-06 | 1.6e-05 (reject) | 5e-06 (reject) |
| Womens E-Mail | Multichannel | spend | +1.1575 | 0.01163 | 0.03488 (reject) | 0.01395 (reject) |
| Womens E-Mail | Phone | visit | +0.0446 | 1.006e-22 | 0 (reject) | 0 (reject) |
| Womens E-Mail | Phone | spend | +0.2325 | 0.1951 | 0.1951 (keep) | 0.1951 (keep) |
| Womens E-Mail | Web | visit | +0.0457 | 2.959e-19 | 0 (reject) | 0 (reject) |
| Womens E-Mail | Web | spend | +0.4163 | 0.03728 | 0.07456 (keep) | 0.04067 (reject) |

</details>

### 4. Sequential Testing / Peeking Audit (A/A Null Simulation)

400 simulated null A/A experiments (`base_rate = 0.0382`, 5,000/arm, 20 interim looks, `alpha = 0.05`):
- **Naive repeated z-test cumulative FPR:** **25.5%** (inflated 5.1× above nominal 5%)
- **mSPRT always-valid cumulative FPR (`tau = 0.05`):** **1.5%**

![Sequential A/A FPR](results/figures/sequential_aa.png)

### 5. Uplift / CATE Meta-Learner Benchmark (Held-Out Criteo)

**Step A — Synthetic ground-truth sanity check** (true CATE known, n = 40,000, test = 12,000; clearly separated from real Criteo results):

| Learner | PEHE (RMSE) | Corr with true τ(x) | Mean pred vs true |
|---|---:|---:|---|
| S-learner (LGBM) | 0.03365 | 0.9610 | 0.0957 vs 0.1043 |
| T-learner (LGBM) | 0.06010 | 0.8813 | 0.1039 vs 0.1043 |
| X-learner (LGBM) | 0.04651 | 0.9187 | 0.1022 vs 0.1043 |
| DR-learner (LGBM) | 0.07377 | 0.8265 | 0.1024 vs 0.1043 |

**Step B — Real Criteo Uplift v2.1 benchmark** (1M stratified sample: 500,000 train / 200,000 val / **300,000** held-out test, 300 paired bootstrap resamples, outcome = `visit`):

| Model | Qini Coeff [95% CI] | Capture @ 10% / 30% | Calib. Slope | Train Time | vs Best (paired 95% CI) |
|---|---|---|---:|---:|---|
| X-learner (LGBM) | 0.3530 [0.2726, 0.4466] | 65.5% / 85.8% | 0.80 | 3.0s | best |
| S-learner (LGBM) | 0.3437 [0.2629, 0.4276] | 60.6% / 84.9% | 1.08 | 1.5s | tied (95% CI) |
| CVR baseline (no uplift) | 0.3377 [0.3057, 0.3734] | 54.8% / 82.1% | n/a | 1.4s | tied (95% CI) |
| S-learner (Logistic) | 0.3355 [0.2957, 0.3740] | 56.2% / 85.3% | 1.32 | 1.1s | tied (95% CI) |
| T-learner (Logistic) | 0.3300 [0.2380, 0.4230] | 68.7% / 83.8% | 1.05 | 1.0s | tied (95% CI) |
| DR-learner (LGBM) | 0.3168 [0.2341, 0.4066] | 60.4% / 81.9% | 0.72 | 5.7s | tied (95% CI) |
| T-learner (LGBM) | 0.3137 [0.2358, 0.4167] | 56.9% / 81.5% | 0.60 | 1.4s | tied (95% CI) |

![Qini curves](results/figures/qini_curves.png)

![Decile calibration](results/figures/decile_calibration.png)

### 6. Quasi-Experimental Observational Methods (DiD, Synthetic Control, Sharp RDD)

| Method | Dataset | Estimate (95% CI) | Robustness / Diagnostic |
|---|---|---|---|
| **2×2 DiD** | Porto Alegre billboard (`billboard_impact.csv`, n=4,600) | **+6.52** ([-1.80, +14.85], `p=0.1243`) | Not significant at 5%; baseline gap (`ctrl_pre=171.6` vs `treat_pre=46.0`) |
| **Synthetic Control** | California Prop 99 (`smoking.csv`, 39 states × 31 yrs) | **-19.51 packs/capita** (vs naive DiD `-27.35`) | Pre-RMSE `1.66`, post/pre ratio `12.4×`, in-space placebo `p=0.0769` |
| **Sharp RDD** | US MLDA age 21 (`drinking.csv`, Carpenter & Dobkin 2009) | **+9.29 deaths/100k** ([6.21, 12.36], `p=3.30e-09`) | Bandwidths: `h=0.75`: +9.46 · `h=1.0`: +9.70 · `h=1.5`: +9.29 · `h=2.0`: +8.38 · Placebos: age 20: +0.71 (`p=0.74`) · age 22: -0.16 (`p=0.93`) |

![Synthetic Control Prop 99](results/figures/synthetic_control.png)

![Sharp RDD MLDA Age 21](results/figures/rdd_mlda.png)

---

## What This Project Deliberately Does Not Claim

- **Not a live production experimentation platform.** There is no live traffic router, telemetry collector, or online user-hashing service here.
- **No causal claims beyond the identification assumptions.** IV/LATE assumes exclusion restriction and monotonicity; Criteo's anonymized covariates exhibit small residual arm shifts at n = 13.98M; DiD assumes parallel trends; Synthetic Control assumes no unmodeled California-specific shocks after 1989; RDD identifies a local effect right at the age-21 cutoff.
- **Raw datasets are not committed** (`data/` is gitignored). Attribution:
  - Diemert, Betlei, Renaudin, Amini (2018), *A Large Scale Benchmark for Uplift Modeling*, AdKDD. Downloaded via Hugging Face mirror (`criteo/criteo-uplift`).
  - Kevin Hillstrom (2008), *MineThatData E-Mail Analytics and Data Mining Challenge*.
  - Abadie, Diamond, Hainmueller (2010), *Synthetic Control Methods for Comparative Case Studies*, JASA (`smoking.csv`); Carpenter & Dobkin (2009), *The Effect of Alcohol Consumption on Mortality*, AEJ (`drinking.csv`); Facure *Causal Inference for the Brave and True* (`billboard_impact.csv`).

## Additional links (preserved from previous README)

- <https://github.com/vijaykrishna11/causal-audit/actions/workflows/ci.yml>
- <https://github.com/vijaykrishna11/causal-audit/actions/workflows/ci.yml/badge.svg>
