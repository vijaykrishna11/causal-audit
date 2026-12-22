"""From-scratch uplift meta-learners (S, T, X, DR), Qini/AUUC metrics, and paired bootstrap CIs.

No black-box causal wrapper libraries (no causalml, econml, scikit-uplift) are used so every
estimator formula and cross-fitting boundary is explicit and verifiable.
"""

from __future__ import annotations

import json
import time
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from causalaudit.config import DATA_PROCESSED_DIR, RESULTS_DIR, ensure_dirs


def _make_lgb_clf(seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def _make_lgb_reg(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


class OutcomeProbBaseline:
    """Naive targeting baseline: rank users by predicted outcome P(Y=1|X), ignoring uplift."""

    def __init__(self, seed: int = 42) -> None:
        self.model = _make_lgb_clf(seed)

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> OutcomeProbBaseline:
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1]


class SLearner:
    """Single-model meta-learner: predicts mu(x, t) and returns mu(x, 1) - mu(x, 0)."""

    def __init__(self, backend: str = "lgb", seed: int = 42) -> None:
        self.backend = backend
        self.seed = seed
        self.scaler: StandardScaler | None = None
        self.model: Any = None

    def _design(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.column_stack([x, t])

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> SLearner:
        xt = self._design(x, t)
        if self.backend == "logistic":
            self.scaler = StandardScaler()
            xt = self.scaler.fit_transform(xt)
            self.model = LogisticRegression(max_iter=500, random_state=self.seed)
        else:
            self.model = _make_lgb_clf(self.seed)
        self.model.fit(xt, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x1 = self._design(x, np.ones(len(x)))
        x0 = self._design(x, np.zeros(len(x)))
        if self.scaler is not None:
            x1 = self.scaler.transform(x1)
            x0 = self.scaler.transform(x0)
        return self.model.predict_proba(x1)[:, 1] - self.model.predict_proba(x0)[:, 1]


class TLearner:
    """Two-model meta-learner: separate mu_1(x) and mu_0(x), returns mu_1(x) - mu_0(x)."""

    def __init__(self, backend: str = "lgb", seed: int = 42) -> None:
        self.backend = backend
        self.seed = seed
        self.scaler: StandardScaler | None = None
        self.m1: Any = None
        self.m0: Any = None

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> TLearner:
        if self.backend == "logistic":
            self.scaler = StandardScaler()
            x_fit = self.scaler.fit_transform(x)
            self.m1 = LogisticRegression(max_iter=500, random_state=self.seed)
            self.m0 = LogisticRegression(max_iter=500, random_state=self.seed + 1)
        else:
            x_fit = x
            self.m1 = _make_lgb_clf(self.seed)
            self.m0 = _make_lgb_clf(self.seed + 1)
        self.m1.fit(x_fit[t == 1], y[t == 1])
        self.m0.fit(x_fit[t == 0], y[t == 0])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_in = self.scaler.transform(x) if self.scaler is not None else x
        return self.m1.predict_proba(x_in)[:, 1] - self.m0.predict_proba(x_in)[:, 1]


class XLearner:
    """X-Learner (Künzel et al. 2019), suited for imbalanced treatment assignment (85/15 in Criteo)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.mu1 = _make_lgb_clf(seed)
        self.mu0 = _make_lgb_clf(seed + 1)
        self.tau1 = _make_lgb_reg(seed + 2)
        self.tau0 = _make_lgb_reg(seed + 3)
        self.prop_p: float = 0.5

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> XLearner:
        m1 = t == 1
        m0 = t == 0
        # Randomized experiment: constant propensity e = P(T=1) is exact and unbiased
        self.prop_p = float(np.mean(m1))
        self.mu1.fit(x[m1], y[m1])
        self.mu0.fit(x[m0], y[m0])
        d1 = y[m1] - self.mu0.predict_proba(x[m1])[:, 1]
        d0 = self.mu1.predict_proba(x[m0])[:, 1] - y[m0]
        self.tau1.fit(x[m1], d1)
        self.tau0.fit(x[m0], d0)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        # Weight toward the arm with smaller variance / larger control model stability
        return self.prop_p * self.tau0.predict(x) + (1.0 - self.prop_p) * self.tau1.predict(x)


class DRLearner:
    """Doubly Robust (AIPW pseudo-outcome) learner with cross-fitted nuisance models."""

    def __init__(self, seed: int = 42, n_splits: int = 3) -> None:
        self.seed = seed
        self.n_splits = n_splits
        self.final_model = _make_lgb_reg(seed + 10)

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> DRLearner:
        n = len(y)
        mu1_hat = np.zeros(n, dtype=float)
        mu0_hat = np.zeros(n, dtype=float)
        e_hat = np.full(n, float(np.mean(t)), dtype=float)
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        for fold, (tr, va) in enumerate(kf.split(x)):
            m1 = _make_lgb_clf(self.seed + fold)
            m0 = _make_lgb_clf(self.seed + 100 + fold)
            t_tr = t[tr]
            m1.fit(x[tr][t_tr == 1], y[tr][t_tr == 1])
            m0.fit(x[tr][t_tr == 0], y[tr][t_tr == 0])
            mu1_hat[va] = m1.predict_proba(x[va])[:, 1]
            mu0_hat[va] = m0.predict_proba(x[va])[:, 1]
            # Clip propensity strictly away from 0/1 even for constant RCT assignment
            e_hat[va] = np.clip(float(np.mean(t_tr)), 0.05, 0.95)

        # AIPW pseudo-outcome: unbiased for CATE tau(x)
        psi = (
            (mu1_hat - mu0_hat)
            + t * (y - mu1_hat) / e_hat
            - (1.0 - t) * (y - mu0_hat) / (1.0 - e_hat)
        )
        self.final_model.fit(x, psi)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.final_model.predict(x)


def qini_curve_and_auuc(
    y: np.ndarray,
    t: np.ndarray,
    score: np.ndarray,
    n_bins: int = 100,
) -> dict[str, Any]:
    """Compute cumulative Qini curve and normalized Qini coefficient (area above random).

    For randomized data, sorts descending by predicted uplift score. At fraction f of total
    population, Qini(f) = Y_T(f) - Y_C(f) * (N_T(f) / N_C(f)). Normalized by total expected
    incremental conversions Qini(1.0) so curves are comparable across samples.
    """
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    s_arr = np.asarray(score, dtype=float)
    n = len(y_arr)
    order = np.argsort(-s_arr, kind="mergesort")
    y_s = y_arr[order]
    t_s = t_arr[order]

    cum_nt = np.cumsum(t_s)
    cum_nc = np.cumsum(1.0 - t_s)
    cum_yt = np.cumsum(y_s * t_s)
    cum_yc = np.cumsum(y_s * (1.0 - t_s))

    # Sample evenly across grid for curve storage & trapezoidal integration
    idx = np.unique(np.linspace(0, n - 1, n_bins, dtype=int))
    fracs = (idx + 1) / n
    nt_g = cum_nt[idx]
    nc_g = cum_nc[idx]
    yt_g = cum_yt[idx]
    yc_g = cum_yc[idx]

    with np.errstate(divide="ignore", invalid="ignore"):
        qini_vals = np.where(nc_g > 0, yt_g - yc_g * (nt_g / nc_g), 0.0)
    qini_total = float(qini_vals[-1])
    # Random baseline goes linearly from (0, 0) to (1, qini_total)
    fracs_full = np.concatenate([[0.0], fracs])
    qini_full = np.concatenate([[0.0], qini_vals])

    # Trapezoidal areas
    area_model = float(np.trapezoid(qini_full, fracs_full))
    area_random = 0.5 * qini_total
    qini_coeff = float((area_model - area_random) / abs(qini_total)) if abs(qini_total) > 1e-12 else 0.0
    # Capture of total incremental visits at top 10% and 30%
    def _capture_at(target_f: float) -> float:
        j = int(np.searchsorted(fracs_full, target_f))
        j = min(j, len(qini_full) - 1)
        return float(qini_full[j] / qini_total) if abs(qini_total) > 1e-12 else 0.0

    # Also compute AUUC (cumulative uplift rate * fraction)
    cum_n = (idx + 1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ate_cum = np.where((nt_g > 0) & (nc_g > 0), yt_g / nt_g - yc_g / nc_g, 0.0)
    auuc_vals = np.concatenate([[0.0], ate_cum * cum_n / n])
    auuc = float(np.trapezoid(auuc_vals, fracs_full) - 0.5 * auuc_vals[-1])

    return {
        "qini_coeff": qini_coeff,
        "auuc_above_random": auuc,
        "total_incremental_hat": qini_total,
        "capture_at_10pct": _capture_at(0.10),
        "capture_at_30pct": _capture_at(0.30),
        "curve_fracs": [round(float(v), 4) for v in fracs_full],
        "curve_qini_norm": [
            round(float(v / qini_total), 4) if abs(qini_total) > 1e-12 else 0.0
            for v in qini_full
        ],
        "curve_random_norm": [round(float(v), 4) for v in fracs_full],
    }


def _fast_qini_coeff(y: np.ndarray, t: np.ndarray, score: np.ndarray, n_grid: int = 50) -> float:
    """Fast scalar Qini coefficient helper for bootstrap resamples."""
    n = len(y)
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    ts = t[order]
    nt = np.cumsum(ts)
    nc = np.cumsum(1.0 - ts)
    yt = np.cumsum(ys * ts)
    yc = np.cumsum(ys * (1.0 - ts))
    idx = np.linspace(0, n - 1, n_grid, dtype=int)
    fracs = np.concatenate([[0.0], (idx + 1) / n])
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(nc[idx] > 0, yt[idx] - yc[idx] * (nt[idx] / nc[idx]), 0.0)
    qt = float(q[-1])
    if abs(qt) < 1e-12:
        return 0.0
    qf = np.concatenate([[0.0], q])
    return float((np.trapezoid(qf, fracs) - 0.5 * qt) / abs(qt))


def decile_calibration_table(
    y: np.ndarray,
    t: np.ndarray,
    score: np.ndarray,
    n_deciles: int = 10,
) -> list[dict[str, Any]]:
    """Compare predicted mean uplift vs observed ATE within each predicted-uplift decile."""
    order = np.argsort(-score, kind="mergesort")
    bins = np.array_split(order, n_deciles)
    rows = []
    for d, idxs in enumerate(bins, start=1):
        yd, td, sd = y[idxs], t[idxs], score[idxs]
        m1, m0 = td == 1, td == 0
        obs_ate = float(yd[m1].mean() - yd[m0].mean()) if (m1.any() and m0.any()) else 0.0
        pred_mean = float(sd.mean())
        rows.append(
            {
                "decile": d,
                "n": int(len(idxs)),
                "pred_mean_uplift": round(pred_mean, 6),
                "obs_ate": round(obs_ate, 6),
                "visit_rate_ctrl": round(float(yd[m0].mean()), 6) if m0.any() else 0.0,
                "visit_rate_treat": round(float(yd[m1].mean()), 6) if m1.any() else 0.0,
            }
        )
    return rows


def calibration_slope(deciles: list[dict[str, Any]]) -> float | None:
    """Weighted OLS slope of observed ATE on predicted mean uplift across deciles (ideal = 1.0)."""
    preds = np.array([r["pred_mean_uplift"] for r in deciles], dtype=float)
    obs = np.array([r["obs_ate"] for r in deciles], dtype=float)
    if np.std(preds) < 1e-12:
        return None
    reg = Ridge(alpha=1e-12).fit(preds[:, None], obs)
    return round(float(reg.coef_[0]), 4)


def _qini_from_sorted_weights(
    ys: np.ndarray,
    ts: np.ndarray,
    w: np.ndarray,
    idx: np.ndarray,
    fracs: np.ndarray,
) -> float:
    """Weighted normalized Qini coefficient on pre-sorted arrays (exact bootstrap)."""
    nt = np.cumsum(w * ts)
    nc = np.cumsum(w * (1.0 - ts))
    yt = np.cumsum(w * ys * ts)
    yc = np.cumsum(w * ys * (1.0 - ts))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(nc[idx] > 0, yt[idx] - yc[idx] * (nt[idx] / nc[idx]), 0.0)
    qt = float(q[-1])
    if abs(qt) < 1e-12:
        return 0.0
    qf = np.concatenate([[0.0], q])
    return float((np.trapezoid(qf, fracs) - 0.5 * qt) / abs(qt))


def paired_bootstrap_qini(
    y: np.ndarray,
    t: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    n_reps: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap Qini coefficients and paired differences against the best model on shared resamples.

    Pre-sorts each model once and applies exact multinomial frequency weights via bincount,
    matching naive row-resampling exactly while avoiding repeated O(n log n) sorts.
    """
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    n = len(y_arr)
    names = list(preds_by_model.keys())
    n_grid = 100
    idx_grid = np.linspace(0, n - 1, n_grid, dtype=int)
    fracs = np.concatenate([[0.0], (idx_grid + 1) / n])

    # Pre-sort each model once
    orders = {m: np.argsort(-np.asarray(preds_by_model[m], dtype=float), kind="mergesort") for m in names}
    sorted_yt = {m: (y_arr[orders[m]], t_arr[orders[m]]) for m in names}
    ones = np.ones(n, dtype=float)
    point = {
        m: _qini_from_sorted_weights(sorted_yt[m][0], sorted_yt[m][1], ones, idx_grid, fracs)
        for m in names
    }
    best_name = max(names, key=lambda m: point[m])

    boot_scores: dict[str, np.ndarray] = {m: np.empty(n_reps, dtype=float) for m in names}
    for b in range(n_reps):
        counts = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)
        for m in names:
            ord_m = orders[m]
            ys, ts = sorted_yt[m]
            boot_scores[m][b] = _qini_from_sorted_weights(ys, ts, counts[ord_m], idx_grid, fracs)

    summary: dict[str, Any] = {}
    for m in names:
        arr = boot_scores[m]
        diff = boot_scores[best_name] - arr
        ci_lo, ci_hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        d_lo, d_hi = float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))
        separable = (m != best_name) and (d_lo > 0.0 or d_hi < 0.0)
        summary[m] = {
            "qini_point": round(float(point[m]), 4),
            "ci_low_95": round(ci_lo, 4),
            "ci_high_95": round(ci_hi, 4),
            "diff_from_best_low_95": round(d_lo, 4),
            "diff_from_best_high_95": round(d_hi, 4),
            "statistically_worse_than_best": bool(separable and d_lo > 0.0),
        }
    return {"best_model": best_name, "n_reps": n_reps, "models": summary}


def run_synthetic_ground_truth_check(n: int = 40000, seed: int = 42) -> dict[str, Any]:
    """Sanity-check all meta-learners on a synthetic DGP where true CATE tau(x) is known."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, 8))
    t = rng.binomial(1, 0.80, size=n).astype(float)
    # Known heterogeneous treatment effect depending on x0, x1, x2
    base_logit = -2.2 + 0.6 * x[:, 0] - 0.5 * x[:, 1] + 0.3 * x[:, 3]
    true_tau_logit = 0.25 + 0.65 * (x[:, 0] > 0.0) - 0.45 * x[:, 1] + 0.35 * np.tanh(x[:, 2])
    p0 = 1.0 / (1.0 + np.exp(-base_logit))
    p1 = 1.0 / (1.0 + np.exp(-(base_logit + true_tau_logit)))
    true_tau = p1 - p0
    prob = np.where(t == 1, p1, p0)
    y = rng.binomial(1, prob).astype(float)

    split = int(0.7 * n)
    x_tr, x_te = x[:split], x[split:]
    t_tr, _ = t[:split], t[split:]
    y_tr, _ = y[:split], y[split:]
    tau_te = true_tau[split:]

    models = {
        "S-learner (LGBM)": SLearner("lgb", seed),
        "T-learner (LGBM)": TLearner("lgb", seed),
        "X-learner (LGBM)": XLearner(seed),
        "DR-learner (LGBM)": DRLearner(seed, n_splits=3),
    }
    out = {}
    for name, mdl in models.items():
        mdl.fit(x_tr, t_tr, y_tr)
        pred = mdl.predict(x_te)
        pehe = float(np.sqrt(np.mean((pred - tau_te) ** 2)))
        corr = float(np.corrcoef(pred, tau_te)[0, 1])
        out[name] = {
            "pehe_rmse": round(pehe, 5),
            "corr_with_true_tau": round(corr, 4),
            "mean_pred": round(float(pred.mean()), 5),
            "mean_true": round(float(tau_te.mean()), 5),
        }
    return {"n_total": n, "n_test": n - split, "models": out}


def run_uplift_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run synthetic DGP sanity check + held-out Criteo Uplift v2.1 benchmark."""
    ensure_dirs()
    seed = int(cfg["seed"])
    u_cfg = cfg["uplift"]
    c_cfg = cfg["datasets"]["criteo"]
    pq_path = DATA_PROCESSED_DIR / c_cfg["parquet_filename"]
    sample_n = int(u_cfg["criteo_sample_n"])
    outcome = str(u_cfg["outcome"])
    feats = c_cfg["features"]

    # 1. Synthetic ground-truth sanity check first (clearly separated from real Criteo results)
    synth = run_synthetic_ground_truth_check(n=int(u_cfg["synthetic_n"]), seed=seed)

    # 2. Sample strictly from Criteo Parquet with DuckDB reservoir sampling
    pq_sql = str(pq_path).replace("'", "''")
    feat_sql = ", ".join(feats)
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            SELECT {feat_sql}, treatment, {outcome} AS y
            FROM read_parquet('{pq_sql}')
            USING SAMPLE {sample_n} ROWS (reservoir, {seed})
            """
        ).fetchdf()
    finally:
        con.close()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    x_all = df[feats].to_numpy(dtype=float)[perm]
    t_all = df["treatment"].to_numpy(dtype=float)[perm]
    y_all = df["y"].to_numpy(dtype=float)[perm]

    n = len(df)
    n_tr = int(n * float(u_cfg["train_frac"]))
    n_va = int(n * float(u_cfg["val_frac"]))
    # Train on train; hold out test strictly untouched until scoring
    x_tr, t_tr, y_tr = x_all[:n_tr], t_all[:n_tr], y_all[:n_tr]
    x_va, t_va, y_va = x_all[n_tr:n_tr + n_va], t_all[n_tr:n_tr + n_va], y_all[n_tr:n_tr + n_va]
    x_te, t_te, y_te = x_all[n_tr + n_va:], t_all[n_tr + n_va:], y_all[n_tr + n_va:]

    models = {
        "CVR baseline (no uplift)": OutcomeProbBaseline(seed),
        "S-learner (Logistic)": SLearner("logistic", seed),
        "T-learner (Logistic)": TLearner("logistic", seed),
        "S-learner (LGBM)": SLearner("lgb", seed),
        "T-learner (LGBM)": TLearner("lgb", seed),
        "X-learner (LGBM)": XLearner(seed),
        "DR-learner (LGBM)": DRLearner(seed, n_splits=3),
    }

    preds_test: dict[str, np.ndarray] = {}
    metrics_test: dict[str, Any] = {}
    metrics_val: dict[str, Any] = {}
    for name, mdl in models.items():
        t0 = time.perf_counter()
        mdl.fit(x_tr, t_tr, y_tr)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        p_te = mdl.predict(x_te)
        pred_s = time.perf_counter() - t1
        p_va = mdl.predict(x_va)

        preds_test[name] = p_te
        q_te = qini_curve_and_auuc(y_te, t_te, p_te, n_bins=100)
        q_va = qini_curve_and_auuc(y_va, t_va, p_va, n_bins=100)
        dec = decile_calibration_table(y_te, t_te, p_te, n_deciles=int(u_cfg["deciles"]))
        slope = calibration_slope(dec) if "CVR baseline" not in name else None

        metrics_val[name] = {"qini_coeff": round(q_va["qini_coeff"], 4)}
        metrics_test[name] = {
            "train_s": round(train_s, 2),
            "pred_s": round(pred_s, 2),
            "qini_coeff": round(q_te["qini_coeff"], 4),
            "auuc_above_random": round(q_te["auuc_above_random"], 6),
            "capture_at_10pct": round(q_te["capture_at_10pct"], 4),
            "capture_at_30pct": round(q_te["capture_at_30pct"], 4),
            "total_incremental_hat": round(q_te["total_incremental_hat"], 1),
            "calibration_slope": slope,
            "deciles": dec,
            "curve_fracs": q_te["curve_fracs"],
            "curve_qini_norm": q_te["curve_qini_norm"],
            "curve_random_norm": q_te["curve_random_norm"],
        }

    paired = paired_bootstrap_qini(
        y_te,
        t_te,
        preds_test,
        n_reps=int(u_cfg["bootstrap_reps"]),
        seed=seed,
    )

    results = {
        "synthetic_ground_truth": synth,
        "criteo_uplift": {
            "sample_n": n,
            "train_n": len(x_tr),
            "val_n": len(x_va),
            "test_n": len(x_te),
            "outcome": outcome,
            "test_ate_obs": round(float(y_te[t_te == 1].mean() - y_te[t_te == 0].mean()), 6),
            "val_metrics": metrics_val,
            "test_metrics": metrics_test,
            "paired_bootstrap": paired,
        },
    }
    out_path = RESULTS_DIR / "uplift_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
