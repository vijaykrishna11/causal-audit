# Decision Memo: CausalAudit Experiment Readout

## Executive Recommendation
1. **Criteo Ad Targeting — Target by Uplift, Not Raw Conversion Probability (with audit caveat):**
   - Overall randomized ad assignment raised visits by **+1.03 pp** (3.82% → 4.85%, +27.1% relative) and conversions by **+0.115 pp** (0.194% → 0.309%, +59.4% relative) across **13,979,592** rows.
   - Only **3.60%** of treated users were actually exposed (`exposure=1`), with `0` control users exposed (one-sided non-compliance). Under exclusion restriction + monotonicity, the IV/LATE effect on exposed compliers is **+28.70 pp** for visits (95% CI [27.91, 29.49]) and **+3.20 pp** for conversions (95% CI [3.01, 3.38]).
   - On held-out test users (n = **300,000**), **X-learner (LGBM)** leads numerically on Qini (**0.3530**, 95% CI [0.2726, 0.4466]), capturing **65.5%** of total incremental visits by targeting the top 10% and **85.8%** at the top 30% — versus **0.3377** Qini (54.8% at top 10%) for naive outcome-probability targeting. **Paired 95% bootstrap CIs overlap zero vs. every other learner** (statistically tied overall Qini), though uplift learners concentrate more incremental visits in the top 10% budget slice.
   - **Important data-integrity caveat (do NOT bury this):** Although every Criteo covariate passes the textbook `|SMD| < 0.10` rule (max |SMD| = **0.0488** on `f3`), at n = 13.98M that shift is dozens of standard errors from zero. Consequently, Lin (2013) regression adjustment shifts the 500k-sample ATE from **+0.99 pp → +0.72 pp** (19.7% variance reduction), and cross-fitted CUPAC shifts it to **+0.64 pp** (25.2% variance reduction). Treat uplift rankings as offline benchmark evidence requiring a clean live holdout before production rollout.

2. **Hillstrom E-Mail Campaign — Ship Men's E-Mail First; Validate Women's E-Mail on Web Segment:**
   - Randomization is cleanly balanced: SRM PASS (`p = 0.9037`), max |SMD| = **0.0076**.
   - **Men's E-Mail vs Control:** +7.66 pp visit lift (`p = 1.36e-112`) and **+$0.77** incremental spend/customer (95% bootstrap CI [$0.48, $1.05], permutation `p = 0.0010`).
   - **Women's E-Mail vs Control:** +4.52 pp visit lift (`p = 2.43e-44`) and **+$0.42** incremental spend/customer (95% bootstrap CI [$0.16, $0.68]).
   - **Skewed-metric & multiple-testing lesson:** Spend is **99.10% zeros** (skewness = 20.6, kurtosis = 510.9). Naive 99th-percentile winsorization collapses every row to **$0.00** — use p99.9 ($233.30) or bootstrap/permutation inference instead. Across 12 subgroup tests (2 arms × 3 channels × 2 outcomes), **11** pass raw `p < 0.05`, **11** pass BH-FDR, and **10** pass Holm-Bonferroni (`Womens E-Mail | Web | spend` fails FWER control).

3. **Experiment Governance — Ban Naive Peeking:**
   - Across 400 simulated null A/A experiments checked at 20 interim looks, naive repeated z-tests produced a **25.5%** false-positive rate (vs 5% nominal). mSPRT always-valid p-values (`tau = 0.05`) held cumulative FPR to **1.5%**.

## What This Analysis Deliberately Does Not Claim
- No live production traffic, no revenue impact claimed beyond the historical public datasets.
- Criteo covariate `f0–f11` meanings are anonymized by Criteo; features exhibit small statistically significant arm shifts at n = 13.98M.
- IV/LATE assumes the exclusion restriction (treatment assignment affects outcome solely via recorded `exposure`). Any ad-auction/logging artifact violating that assumption biases LATE.
- No observational quasi-experiments (DiD / synthetic control) are included in v0.1.
