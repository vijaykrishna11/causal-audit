"""Causal inference estimators, variance reduction, multiple testing, and sequential tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from causalaudit.config import DATA_PROCESSED_DIR, RESULTS_DIR, ensure_dirs


def difference_in_means_welch(
    y_treat: np.ndarray,
    y_ctrl: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Welch two-sample difference in means with CI and p-value."""
    yt = np.asarray(y_treat, dtype=float)
    yc = np.asarray(y_ctrl, dtype=float)
    nt, nc = len(yt), len(yc)
    mt, mc = float(yt.mean()), float(yc.mean())
    vt, vc = float(yt.var(ddof=1)), float(yc.var(ddof=1))
    diff = mt - mc
    se = math.sqrt(vt / nt + vc / nc)
    if se == 0.0:
        return {
            "mean_treat": mt, "mean_ctrl": mc, "ate": diff, "se": 0.0,
            "ci_low": diff, "ci_high": diff, "p_value": 1.0, "n_treat": nt, "n_ctrl": nc,
        }
    t_stat = diff / se
    # Welch-Satterthwaite degrees of freedom
    num = (vt / nt + vc / nc) ** 2
    den = (vt / nt) ** 2 / (nt - 1) + (vc / nc) ** 2 / (nc - 1)
    df_ws = num / den
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df_ws))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df_ws))
    rel_lift = float(diff / mc) if mc != 0 else None
    return {
        "mean_treat": mt,
        "mean_ctrl": mc,
        "ate": diff,
        "rel_lift": rel_lift,
        "se": se,
        "ci_low": diff - crit * se,
        "ci_high": diff + crit * se,
        "t_stat": t_stat,
        "p_value": p_val,
        "n_treat": nt,
        "n_ctrl": nc,
    }


def bootstrap_diff_in_means(
    y_treat: np.ndarray,
    y_ctrl: np.ndarray,
    n_reps: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Non-parametric percentile bootstrap CI for difference in means (vectorized chunked)."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_treat, dtype=float)
    yc = np.asarray(y_ctrl, dtype=float)
    nt, nc = len(yt), len(yc)
    obs_diff = float(yt.mean() - yc.mean())
    diffs = np.empty(n_reps, dtype=float)
    chunk = min(100, n_reps)
    idx = 0
    while idx < n_reps:
        b = min(chunk, n_reps - idx)
        # Draw directly in chunks to bound peak memory even on large samples
        for k in range(b):
            t_mean = yt[rng.integers(0, nt, size=nt)].mean()
            c_mean = yc[rng.integers(0, nc, size=nc)].mean()
            diffs[idx + k] = t_mean - c_mean
        idx += b
    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    return {
        "ate": obs_diff,
        "se_boot": float(diffs.std(ddof=1)),
        "ci_low": lo,
        "ci_high": hi,
        "n_reps": n_reps,
    }


def permutation_test_diff(
    y_treat: np.ndarray,
    y_ctrl: np.ndarray,
    n_reps: int = 2000,
    seed: int = 42,
) -> float:
    """Two-sided permutation test p-value for difference in means."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_treat, dtype=float)
    yc = np.asarray(y_ctrl, dtype=float)
    nt = len(yt)
    pooled = np.concatenate([yt, yc])
    total = pooled.sum()
    n_all = len(pooled)
    nc = n_all - nt
    obs = abs(float(yt.mean() - yc.mean()))
    exceed = 0
    for _ in range(n_reps):
        perm = rng.permutation(pooled)
        st = perm[:nt].sum()
        diff = abs(st / nt - (total - st) / nc)
        if diff >= obs:
            exceed += 1
    return float((exceed + 1) / (n_reps + 1))


def lin_regression_adjustment(
    y: np.ndarray,
    t: np.ndarray,
    x: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Lin (2013) fully-interacted OLS estimator with HC1 robust standard errors.

    Fits: Y ~ 1 + T + (X - X_bar) + T * (X - X_bar)
    Guaranteed asymptotically no higher variance than difference-in-means under randomization.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    xc = x_arr - x_arr.mean(axis=0, keepdims=True)
    # Build design matrix [1, T, Xc, T * Xc]
    design = np.column_stack([np.ones(len(y_arr)), t_arr, xc, t_arr[:, None] * xc])
    model = sm.OLS(y_arr, design).fit(cov_type="HC1")
    ate = float(model.params[1])
    se = float(model.bse[1])
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p_val = float(model.pvalues[1])
    # Baseline Welch SE for variance reduction comparison
    unadj = difference_in_means_welch(y_arr[t_arr == 1], y_arr[t_arr == 0], alpha=alpha)
    var_ratio = (se ** 2) / (unadj["se"] ** 2) if unadj["se"] > 0 else 1.0
    return {
        "ate": ate,
        "se": se,
        "ci_low": ate - z_crit * se,
        "ci_high": ate + z_crit * se,
        "p_value": p_val,
        "unadjusted_ate": unadj["ate"],
        "unadjusted_se": unadj["se"],
        "variance_reduction_pct": round(100.0 * (1.0 - var_ratio), 2),
        "r_squared": round(float(model.rsquared), 6),
    }


def cupac_crossfit_adjustment(
    y: np.ndarray,
    t: np.ndarray,
    x: np.ndarray,
    n_splits: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-fitted CUPAC-style ML covariate adjustment (no pre-period panel required).

    Predicts outcome Y solely from covariates X (blind to treatment T) via K-fold cross-fitting
    so predictions remain independent of randomized treatment, then applies theta-scaled centering.
    Explicitly distinct from classic CUPED which uses a pre-treatment observation of Y.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    x_arr = np.asarray(x, dtype=float)

    oof_pred = np.zeros(len(y_arr), dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in kf.split(x_arr):
        reg = Ridge(alpha=10.0)
        reg.fit(x_arr[tr_idx], y_arr[tr_idx])
        oof_pred[va_idx] = reg.predict(x_arr[va_idx])

    g_centered = oof_pred - oof_pred.mean()
    var_g = float(np.var(g_centered, ddof=1))
    theta = float(np.cov(y_arr, g_centered, ddof=1)[0, 1] / var_g) if var_g > 0 else 0.0
    corr = float(np.corrcoef(y_arr, oof_pred)[0, 1]) if var_g > 0 else 0.0
    y_adj = y_arr - theta * g_centered

    unadj = difference_in_means_welch(y_arr[t_arr == 1], y_arr[t_arr == 0], alpha=alpha)
    adj = difference_in_means_welch(y_adj[t_arr == 1], y_adj[t_arr == 0], alpha=alpha)
    var_ratio = (adj["se"] ** 2) / (unadj["se"] ** 2) if unadj["se"] > 0 else 1.0
    return {
        "ate": adj["ate"],
        "se": adj["se"],
        "ci_low": adj["ci_low"],
        "ci_high": adj["ci_high"],
        "p_value": adj["p_value"],
        "unadjusted_ate": unadj["ate"],
        "unadjusted_se": unadj["se"],
        "theta": round(theta, 6),
        "oof_corr_with_y": round(corr, 6),
        "theoretical_vr_r2_pct": round(100.0 * (corr ** 2), 2),
        "measured_variance_reduction_pct": round(100.0 * (1.0 - var_ratio), 2),
    }


def wald_iv_late(
    y: np.ndarray,
    d: np.ndarray,
    z: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Wald / 2SLS IV estimator for Local Average Treatment Effect (LATE / CACE).

    Uses randomized assignment Z (treatment) as instrument for received exposure D.
    Delta-method / sandwich variance for ratio estimator:
        LATE = E[Y|Z=1] - E[Y|Z=0] / (E[D|Z=1] - E[D|Z=0])
    Assumes: (1) randomization of Z, (2) exclusion restriction (Z affects Y only via D),
    (3) monotonicity (no defiers), (4) non-zero first stage.
    """
    y_arr = np.asarray(y, dtype=float)
    d_arr = np.asarray(d, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    m1 = z_arr == 1
    m0 = z_arr == 0
    n1, n0 = int(m1.sum()), int(m0.sum())

    itt_y = float(y_arr[m1].mean() - y_arr[m0].mean())
    itt_d = float(d_arr[m1].mean() - d_arr[m0].mean())
    if abs(itt_d) < 1e-12:
        raise ValueError("First-stage compliance is zero; IV estimator is undefined.")

    # First-stage F-statistic (square of Welch t-stat)
    fs = difference_in_means_welch(d_arr[m1], d_arr[m0], alpha=alpha)
    f_stat = float(fs["t_stat"] ** 2)

    late = itt_y / itt_d
    # Residualized IV variance (equivalent to robust 2SLS standard error)
    r = y_arr - late * d_arr
    var_r1 = float(r[m1].var(ddof=1))
    var_r0 = float(r[m0].var(ddof=1))
    se_late = math.sqrt(var_r1 / n1 + var_r0 / n0) / abs(itt_d)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p_late = float(2.0 * stats.norm.sf(abs(late / se_late))) if se_late > 0 else 1.0

    # ITT stats for comparison
    itt_stats = difference_in_means_welch(y_arr[m1], y_arr[m0], alpha=alpha)
    return {
        "itt_y": itt_y,
        "itt_se": itt_stats["se"],
        "itt_ci_low": itt_stats["ci_low"],
        "itt_ci_high": itt_stats["ci_high"],
        "itt_p_value": itt_stats["p_value"],
        "first_stage_compliance": itt_d,
        "first_stage_f_stat": f_stat,
        "late_iv": late,
        "late_se": se_late,
        "late_ci_low": late - z_crit * se_late,
        "late_ci_high": late + z_crit * se_late,
        "late_p_value": p_late,
        "assumptions": [
            "Random assignment of treatment Z",
            "Exclusion restriction: Z affects outcome only through recorded exposure D",
            "Monotonicity: no defiers (automatic if one-sided non-compliance holds)",
            "Strong first stage (rule of thumb F >> 10)",
        ],
    }


def wald_iv_from_sufficient_stats(
    n1: int,
    n0: int,
    sum_y1: float,
    sum_y0: float,
    sum_d1: float,
    sum_d0: float,
    sum_y1_sq: float,
    sum_y0_sq: float,
    sum_d1_sq: float,
    sum_d0_sq: float,
    sum_yd1: float,
    sum_yd0: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact full-dataset (~14M row) ITT, first-stage F, and robust 2SLS LATE from SQL moments."""
    my1, my0 = sum_y1 / n1, sum_y0 / n0
    md1, md0 = sum_d1 / n1, sum_d0 / n0
    itt_y = my1 - my0
    itt_d = md1 - md0

    vy1 = (sum_y1_sq - n1 * my1 * my1) / (n1 - 1)
    vy0 = (sum_y0_sq - n0 * my0 * my0) / (n0 - 1)
    vd1 = (sum_d1_sq - n1 * md1 * md1) / (n1 - 1)
    vd0 = (sum_d0_sq - n0 * md0 * md0) / (n0 - 1)
    cyd1 = (sum_yd1 - n1 * my1 * md1) / (n1 - 1)
    cyd0 = (sum_yd0 - n0 * my0 * md0) / (n0 - 1)

    se_itt_y = math.sqrt(vy1 / n1 + vy0 / n0)
    se_itt_d = math.sqrt(vd1 / n1 + vd0 / n0)
    f_stat = (itt_d / se_itt_d) ** 2

    late = itt_y / itt_d
    # Var(Y - late * D) = Var(Y) + late^2 Var(D) - 2*late*Cov(Y, D)
    vr1 = max(vy1 + late * late * vd1 - 2.0 * late * cyd1, 0.0)
    vr0 = max(vy0 + late * late * vd0 - 2.0 * late * cyd0, 0.0)
    se_late = math.sqrt(vr1 / n1 + vr0 / n0) / abs(itt_d)

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "n_treat": int(n1),
        "n_ctrl": int(n0),
        "mean_y_treat": float(my1),
        "mean_y_ctrl": float(my0),
        "itt_y": float(itt_y),
        "itt_rel_lift": float(itt_y / my0) if my0 != 0 else None,
        "itt_se": float(se_itt_y),
        "itt_ci_low": float(itt_y - z_crit * se_itt_y),
        "itt_ci_high": float(itt_y + z_crit * se_itt_y),
        "itt_p_value": float(2.0 * stats.norm.sf(abs(itt_y / se_itt_y))),
        "exposure_treat": float(md1),
        "exposure_ctrl": float(md0),
        "first_stage_compliance": float(itt_d),
        "first_stage_f_stat": float(f_stat),
        "late_iv": float(late),
        "late_se": float(se_late),
        "late_ci_low": float(late - z_crit * se_late),
        "late_ci_high": float(late + z_crit * se_late),
        "late_p_value": float(2.0 * stats.norm.sf(abs(late / se_late))),
    }


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Step-down Holm-Bonferroni correction controlling Family-Wise Error Rate (FWER)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = p_values[idx] * (m - rank)
        running_max = max(running_max, scaled)
        adj[idx] = min(1.0, running_max)
    return [
        {"raw_p": float(p_values[i]), "holm_p": float(adj[i]), "reject": bool(adj[i] < alpha)}
        for i in range(m)
    ]


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Step-up Benjamini-Hochberg correction controlling False Discovery Rate (FDR)."""
    m = len(p_values)
    order = np.argsort(p_values)[::-1]
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for k, idx in enumerate(order):
        rank = m - k
        scaled = p_values[idx] * m / rank
        running_min = min(running_min, scaled)
        adj[idx] = min(1.0, running_min)
    return [
        {"raw_p": float(p_values[i]), "bh_q": float(adj[i]), "reject": bool(adj[i] < alpha)}
        for i in range(m)
    ]


def msprt_pvalue(
    mean_t: float,
    mean_c: float,
    var_t: float,
    var_c: float,
    n_t: int,
    n_c: int,
    tau: float = 0.05,
) -> float:
    """Two-sided Gaussian mixture Sequential Probability Ratio Test (mSPRT) p-value component.

    From Johari, Koomen, Pekelis, Walsh (2017): Always Valid Inference.
    Returns 1 / Lambda_t (capped at 1.0); running minimum across looks is always-valid.
    """
    v = var_t / n_t + var_c / n_c
    if v <= 0:
        return 1.0
    theta = mean_t - mean_c
    t2 = tau * tau
    log_lambda = 0.5 * math.log(v / (v + t2)) + 0.5 * (theta * theta * t2) / (v * (v + t2))
    # Cap overflow safely
    if log_lambda > 500:
        return 0.0
    return float(min(1.0, math.exp(-log_lambda)))


def simulate_aa_peeking_vs_msprt(
    n_experiments: int = 400,
    n_per_arm: int = 5000,
    n_looks: int = 20,
    alpha: float = 0.05,
    tau: float = 0.05,
    base_rate: float = 0.047,
    seed: int = 2026,
) -> dict[str, Any]:
    """Empirical A/A simulation showing naive peeking FPR inflation vs mSPRT always-valid bound."""
    rng = np.random.default_rng(seed)
    look_ns = np.linspace(n_per_arm // n_looks, n_per_arm, n_looks, dtype=int)
    naive_rejected = np.zeros((n_experiments, n_looks), dtype=bool)
    msprt_rejected = np.zeros((n_experiments, n_looks), dtype=bool)

    for e in range(n_experiments):
        yt = rng.binomial(1, base_rate, size=n_per_arm).astype(float)
        yc = rng.binomial(1, base_rate, size=n_per_arm).astype(float)
        cs_t = np.cumsum(yt)
        cs_c = np.cumsum(yc)
        cs_t2 = np.cumsum(yt * yt)
        cs_c2 = np.cumsum(yc * yc)

        seen_naive = False
        min_msprt_p = 1.0
        for j, n in enumerate(look_ns):
            mt = cs_t[n - 1] / n
            mc = cs_c[n - 1] / n
            vt = max((cs_t2[n - 1] - n * mt * mt) / max(n - 1, 1), 1e-12)
            vc = max((cs_c2[n - 1] - n * mc * mc) / max(n - 1, 1), 1e-12)
            se = math.sqrt(vt / n + vc / n)
            p_naive = float(2.0 * stats.norm.sf(abs((mt - mc) / se)))
            if p_naive < alpha:
                seen_naive = True
            naive_rejected[e, j] = seen_naive

            p_seq = msprt_pvalue(mt, mc, vt, vc, int(n), int(n), tau=tau)
            min_msprt_p = min(min_msprt_p, p_seq)
            msprt_rejected[e, j] = min_msprt_p < alpha

    return {
        "n_experiments": n_experiments,
        "n_per_arm": n_per_arm,
        "n_looks": n_looks,
        "alpha": alpha,
        "msprt_tau": tau,
        "base_rate": base_rate,
        "look_ns": [int(n) for n in look_ns],
        "naive_cumulative_fpr": [round(float(x), 4) for x in naive_rejected.mean(axis=0)],
        "msprt_cumulative_fpr": [round(float(x), 4) for x in msprt_rejected.mean(axis=0)],
        "final_naive_fpr": round(float(naive_rejected[:, -1].mean()), 4),
        "final_msprt_fpr": round(float(msprt_rejected[:, -1].mean()), 4),
        "single_final_look_note": (
            "A single fixed-horizon test at the final look has nominal alpha=0.05; "
            "repeatedly checking across 20 looks inflates naive FPR well past 5%, "
            "while mSPRT keeps cumulative FPR <= alpha."
        ),
    }


def _criteo_sql_moments(parquet_path: Path, outcome: str) -> dict[str, Any]:
    """Compute exact full-table (~13.98M row) ITT + IV sufficient statistics in DuckDB."""
    pq = str(parquet_path).replace("'", "''")
    con = duckdb.connect()
    try:
        rows = con.execute(
            f"""
            SELECT
                treatment,
                COUNT(*) AS n,
                SUM({outcome}) AS sum_y,
                SUM(exposure) AS sum_d,
                SUM({outcome} * {outcome}) AS sum_y2,
                SUM(exposure * exposure) AS sum_d2,
                SUM({outcome} * exposure) AS sum_yd
            FROM read_parquet('{pq}')
            GROUP BY treatment ORDER BY treatment
            """
        ).fetchall()
    finally:
        con.close()
    r0, r1 = rows[0], rows[1]
    return wald_iv_from_sufficient_stats(
        n1=int(r1[1]), n0=int(r0[1]),
        sum_y1=float(r1[2]), sum_y0=float(r0[2]),
        sum_d1=float(r1[3]), sum_d0=float(r0[3]),
        sum_y1_sq=float(r1[4]), sum_y0_sq=float(r0[4]),
        sum_d1_sq=float(r1[5]), sum_d0_sq=float(r0[5]),
        sum_yd1=float(r1[6]), sum_yd0=float(r0[6]),
    )


def run_all_inference(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full causal inference suite on Criteo, Hillstrom, and A/A sequential simulation."""
    ensure_dirs()
    seed = int(cfg["seed"])
    c_cfg = cfg["datasets"]["criteo"]
    c_pq = DATA_PROCESSED_DIR / c_cfg["parquet_filename"]
    h_pq = DATA_PROCESSED_DIR / cfg["datasets"]["hillstrom"]["parquet_filename"]

    # 1. Exact full-scale (~14M row) Criteo ITT & IV (LATE) for both visit and conversion
    criteo_visit_full = _criteo_sql_moments(c_pq, "visit")
    criteo_conv_full = _criteo_sql_moments(c_pq, "conversion")

    # 2. Criteo sample for Lin (2013) regression adjustment & cross-fitted CUPAC
    n_cupac = int(cfg["inference"]["criteo_cupac_sample_n"])
    pq_sql = str(c_pq).replace("'", "''")
    con = duckdb.connect()
    try:
        sample_df = con.execute(
            f"""
            SELECT f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, treatment, exposure, visit, conversion
            FROM read_parquet('{pq_sql}')
            USING SAMPLE {n_cupac} ROWS (reservoir, {seed})
            """
        ).fetchdf()
    finally:
        con.close()

    x_c = sample_df[c_cfg["features"]].to_numpy(dtype=float)
    t_c = sample_df["treatment"].to_numpy(dtype=float)
    y_c_visit = sample_df["visit"].to_numpy(dtype=float)

    lin_visit = lin_regression_adjustment(y_c_visit, t_c, x_c)
    cupac_visit = cupac_crossfit_adjustment(y_c_visit, t_c, x_c, n_splits=5, seed=seed)

    # 3. Hillstrom 3-arm RCT: binary + skewed revenue + multiple testing
    hdf = pd.read_parquet(h_pq)
    boot_reps = int(cfg["inference"]["bootstrap_reps_hillstrom"])
    ctrl = hdf[hdf["segment"] == "No E-Mail"]
    hillstrom_arms: dict[str, Any] = {}
    for arm in ("Mens E-Mail", "Womens E-Mail"):
        sub = hdf[hdf["segment"] == arm]
        visit_res = difference_in_means_welch(sub["visit"], ctrl["visit"])
        conv_res = difference_in_means_welch(sub["conversion"], ctrl["conversion"])
        spend_welch = difference_in_means_welch(sub["spend"], ctrl["spend"])
        spend_boot = bootstrap_diff_in_means(sub["spend"], ctrl["spend"], n_reps=boot_reps, seed=seed)
        spend_perm_p = permutation_test_diff(sub["spend"], ctrl["spend"], n_reps=1000, seed=seed)
        # Winsorized at 99th (collapses to $0 due to 99.1% zeros!) and 99.9th percentile (pooled)
        pooled_spend = np.concatenate([sub["spend"], ctrl["spend"]])
        cap_99 = float(np.quantile(pooled_spend, 0.99))
        cap_999 = float(np.quantile(pooled_spend, 0.999))
        spend_win_999 = difference_in_means_welch(
            np.minimum(sub["spend"], cap_999), np.minimum(ctrl["spend"], cap_999)
        )
        spend_log = difference_in_means_welch(np.log1p(sub["spend"]), np.log1p(ctrl["spend"]))

        # Lin adjustment using pre-treatment covariates
        pair = hdf[hdf["segment"].isin([arm, "No E-Mail"])].copy()
        pair_t = (pair["segment"] == arm).astype(float).to_numpy()
        pair_x = pd.get_dummies(
            pair[["recency", "history", "mens", "womens", "newbie", "channel", "zip_code"]],
            drop_first=True,
            dtype=float,
        ).to_numpy(dtype=float)
        lin_spend = lin_regression_adjustment(pair["spend"].to_numpy(dtype=float), pair_t, pair_x)
        lin_h_visit = lin_regression_adjustment(pair["visit"].to_numpy(dtype=float), pair_t, pair_x)

        hillstrom_arms[arm] = {
            "visit_welch": visit_res,
            "visit_lin": lin_h_visit,
            "conversion_welch": conv_res,
            "spend_welch": spend_welch,
            "spend_bootstrap": spend_boot,
            "spend_perm_p": spend_perm_p,
            "spend_p99_cap_note": cap_99,
            "spend_winsorized_p999": {"cap": cap_999, **spend_win_999},
            "spend_log1p": spend_log,
            "spend_lin": lin_spend,
        }

    # Multiple-testing correction across (2 arms × 3 channels × 2 outcomes = 12 tests)
    mt_rows = []
    for arm in ("Mens E-Mail", "Womens E-Mail"):
        for ch in sorted(hdf["channel"].unique()):
            st = hdf[(hdf["segment"] == arm) & (hdf["channel"] == ch)]
            sc = hdf[(hdf["segment"] == "No E-Mail") & (hdf["channel"] == ch)]
            for out_col in ("visit", "spend"):
                res = difference_in_means_welch(st[out_col], sc[out_col])
                mt_rows.append(
                    {
                        "arm": arm,
                        "channel": str(ch),
                        "outcome": out_col,
                        "ate": round(res["ate"], 5),
                        "se": round(res["se"], 5),
                        "raw_p": float(res["p_value"]),
                    }
                )
    raw_ps = [r["raw_p"] for r in mt_rows]
    holm = holm_bonferroni(raw_ps, alpha=0.05)
    bh = benjamini_hochberg(raw_ps, alpha=0.05)
    for i, r in enumerate(mt_rows):
        r["raw_reject_05"] = bool(r["raw_p"] < 0.05)
        r["holm_p"] = round(holm[i]["holm_p"], 6)
        r["holm_reject_05"] = holm[i]["reject"]
        r["bh_q"] = round(bh[i]["bh_q"], 6)
        r["bh_reject_05"] = bh[i]["reject"]

    # 4. Sequential peeking vs mSPRT A/A calibration
    seq_cfg = cfg["inference"]["sequential"]
    seq_res = simulate_aa_peeking_vs_msprt(
        n_experiments=int(seq_cfg["n_experiments"]),
        n_per_arm=int(seq_cfg["n_per_arm"]),
        n_looks=int(seq_cfg["n_looks"]),
        alpha=float(seq_cfg["alpha"]),
        tau=float(seq_cfg["msprt_tau"]),
        base_rate=float(criteo_visit_full["mean_y_ctrl"]),
        seed=seed,
    )

    results = {
        "criteo_full": {
            "n_rows_exact": criteo_visit_full["n_treat"] + criteo_visit_full["n_ctrl"],
            "visit": criteo_visit_full,
            "conversion": criteo_conv_full,
        },
        "criteo_variance_reduction": {
            "sample_n": int(len(sample_df)),
            "outcome": "visit",
            "lin_2013": lin_visit,
            "cupac_ridge_5fold": cupac_visit,
        },
        "hillstrom": {
            "arms_vs_control": hillstrom_arms,
            "multiple_testing_12_subgroups": {
                "n_tests": len(mt_rows),
                "raw_rejections": sum(1 for r in mt_rows if r["raw_reject_05"]),
                "holm_rejections": sum(1 for r in mt_rows if r["holm_reject_05"]),
                "bh_fdr_rejections": sum(1 for r in mt_rows if r["bh_reject_05"]),
                "tests": mt_rows,
            },
        },
        "sequential_aa_audit": seq_res,
    }
    out_path = RESULTS_DIR / "inference_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
