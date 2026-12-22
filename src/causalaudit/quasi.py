"""Quasi-experimental causal inference: DiD, Synthetic Control, and Regression Discontinuity (RDD).

Every estimator is implemented from scratch (numpy/scipy/statsmodels) on three classic real
public datasets:
- Abadie et al. (2010) California Proposition 99 (`smoking.csv`) -> Synthetic Control + in-space placebos + DiD
- Billboard geo-campaign (`billboard_impact.csv`) -> 2x2 Difference-in-Differences with HC1 SEs
- Carpenter & Dobkin (2009) US MLDA age 21 (`drinking.csv`) -> Sharp RDD (triangular kernel local linear + bandwidth & placebo-cutoff checks)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from causalaudit.config import DATA_RAW_DIR, RESULTS_DIR, ensure_dirs
from causalaudit.data import download_file

QUASI_URLS = {
    "smoking.csv": "https://raw.githubusercontent.com/matheusfacure/python-causality-handbook/master/causal-inference-for-the-brave-and-true/data/smoking.csv",
    "billboard_impact.csv": "https://raw.githubusercontent.com/matheusfacure/python-causality-handbook/master/causal-inference-for-the-brave-and-true/data/billboard_impact.csv",
    "drinking.csv": "https://raw.githubusercontent.com/matheusfacure/python-causality-handbook/master/causal-inference-for-the-brave-and-true/data/drinking.csv",
}


def download_quasi_datasets(raw_dir: Path | None = None) -> dict[str, Any]:
    """Download classic public quasi-experimental CSVs into data/raw/quasi/ (gitignored)."""
    target = (raw_dir or DATA_RAW_DIR) / "quasi"
    target.mkdir(parents=True, exist_ok=True)
    info = {}
    for fname, url in QUASI_URLS.items():
        info[fname] = download_file(url, target / fname, timeout=30)
    return info


def estimate_did_2x2(
    df: pd.DataFrame,
    outcome_col: str,
    treat_col: str,
    post_col: str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Classic 2x2 Difference-in-Differences via OLS with HC1 heteroskedasticity-robust SEs."""
    y = df[outcome_col].to_numpy(dtype=float)
    tr = df[treat_col].to_numpy(dtype=float)
    po = df[post_col].to_numpy(dtype=float)
    inter = tr * po
    design = np.column_stack([np.ones(len(y)), tr, po, inter])
    fit = sm.OLS(y, design).fit(cov_type="HC1")
    att = float(fit.params[3])
    se = float(fit.bse[3])
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "att": round(att, 4),
        "se": round(se, 4),
        "ci_low": round(att - z * se, 4),
        "ci_high": round(att + z * se, 4),
        "p_value": float(fit.pvalues[3]),
        "means": {
            "ctrl_pre": round(float(y[(tr == 0) & (po == 0)].mean()), 4),
            "ctrl_post": round(float(y[(tr == 0) & (po == 1)].mean()), 4),
            "treat_pre": round(float(y[(tr == 1) & (po == 0)].mean()), 4),
            "treat_post": round(float(y[(tr == 1) & (po == 1)].mean()), 4),
        },
        "n_rows": int(len(y)),
    }


def solve_synthetic_control_weights(
    y_treated_pre: np.ndarray,
    y_donors_pre: np.ndarray,
) -> np.ndarray:
    """Solve convex simplex donor weights minimizing pre-treatment MSE (w >= 0, sum(w) = 1)."""
    k = y_donors_pre.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=float)

    def _loss(w: np.ndarray) -> float:
        diff = y_treated_pre - y_donors_pre @ w
        return float(np.mean(diff * diff))

    res = optimize.minimize(
        _loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def run_synthetic_control_smoking(csv_path: Path) -> dict[str, Any]:
    """Run Abadie et al. (2010) California Proposition 99 Synthetic Control + placebo permutation."""
    df = pd.read_csv(csv_path)
    # Identify outcome / state / year columns cleanly (Mixtape/Facure schema)
    panel = df.pivot(index="year", columns="state", values="cigsale").sort_index()
    years = panel.index.to_numpy(dtype=int)
    pre_mask = years < 1989
    post_mask = years >= 1989

    treated_state = int(df.loc[df["california"] == 1, "state"].iloc[0])
    donor_states = [int(c) for c in panel.columns if int(c) != treated_state]

    y_tr = panel[treated_state].to_numpy(dtype=float)
    y_don = panel[donor_states].to_numpy(dtype=float)

    w = solve_synthetic_control_weights(y_tr[pre_mask], y_don[pre_mask])
    y_synth = y_don @ w
    gap = y_tr - y_synth

    pre_rmse = float(np.sqrt(np.mean(gap[pre_mask] ** 2)))
    post_rmse = float(np.sqrt(np.mean(gap[post_mask] ** 2)))
    post_att = float(np.mean(gap[post_mask]))
    ratio = post_rmse / pre_rmse if pre_rmse > 1e-9 else float("inf")

    # Simple state-year DiD comparison on the same panel (pre vs post)
    did_df = df.copy()
    did_df["post"] = (did_df["year"] >= 1989).astype(int)
    did_df["treat"] = did_df["california"].astype(int)
    did_cmp = estimate_did_2x2(did_df, "cigsale", "treat", "post")

    # In-space placebo permutation test across all donor states (Abadie et al. 2010)
    placebo_ratios = [ratio]
    placebo_gaps: list[dict[str, Any]] = []
    for j, st in enumerate(donor_states):
        y_p = y_don[:, j]
        others = np.delete(y_don, j, axis=1)
        wp = solve_synthetic_control_weights(y_p[pre_mask], others[pre_mask])
        gp = y_p - others @ wp
        p_pre = float(np.sqrt(np.mean(gp[pre_mask] ** 2)))
        p_post = float(np.sqrt(np.mean(gp[post_mask] ** 2)))
        r_p = p_post / p_pre if p_pre > 1e-9 else float("inf")
        placebo_ratios.append(r_p)
        if p_pre <= 2.0 * pre_rmse:  # well-matched placebos for plotting
            placebo_gaps.append({"state": st, "pre_rmse": round(p_pre, 3), "gaps": [round(float(v), 2) for v in gp]})

    rank_p = float(sum(1 for r in placebo_ratios if r >= ratio) / len(placebo_ratios))
    top_donors = sorted(
        [{"state": int(donor_states[i]), "weight": round(float(w[i]), 4)} for i in range(len(w)) if w[i] >= 0.01],
        key=lambda r: r["weight"],
        reverse=True,
    )

    return {
        "dataset": "Abadie et al. (2010) California Prop 99 (smoking.csv)",
        "n_states": int(panel.shape[1]),
        "n_years": int(panel.shape[0]),
        "intervention_year": 1989,
        "pre_rmse": round(pre_rmse, 3),
        "post_rmse": round(post_rmse, 3),
        "post_over_pre_rmspe_ratio": round(ratio, 2),
        "avg_post_gap_packs_per_capita": round(post_att, 2),
        "placebo_p_value_rmspe": round(rank_p, 4),
        "n_placebo_units_total": len(placebo_ratios),
        "top_donor_weights": top_donors,
        "years": [int(y) for y in years],
        "california": [round(float(v), 2) for v in y_tr],
        "synthetic_california": [round(float(v), 2) for v in y_synth],
        "gap": [round(float(v), 2) for v in gap],
        "well_matched_placebos_for_plot": placebo_gaps[:12],
        "naive_did_comparison": did_cmp,
    }


def estimate_sharp_rdd(
    x: np.ndarray,
    y: np.ndarray,
    cutoff: float,
    bandwidth: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Local linear Sharp RDD with triangular kernel weights and HC1 robust SEs."""
    xc = np.asarray(x, dtype=float) - cutoff
    yv = np.asarray(y, dtype=float)
    mask = np.abs(xc) <= bandwidth
    xb = xc[mask]
    yb = yv[mask]
    d = (xb >= 0.0).astype(float)
    # Triangular kernel weight: linearly decays from 1 at cutoff to 0 at edge of bandwidth
    w = np.clip(1.0 - np.abs(xb) / bandwidth, 0.0, 1.0)
    design = np.column_stack([np.ones(len(xb)), d, xb, d * xb])
    fit = sm.WLS(yb, design, weights=w).fit(cov_type="HC1")
    tau = float(fit.params[1])
    se = float(fit.bse[1])
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "cutoff": cutoff,
        "bandwidth": bandwidth,
        "tau": round(tau, 4),
        "se": round(se, 4),
        "ci_low": round(tau - z * se, 4),
        "ci_high": round(tau + z * se, 4),
        "p_value": float(fit.pvalues[1]),
        "n_in_bandwidth": int(len(xb)),
        "n_left": int((d == 0).sum()),
        "n_right": int((d == 1).sum()),
    }


def run_rdd_mlda(csv_path: Path) -> dict[str, Any]:
    """Run Sharp RDD on Carpenter & Dobkin (2009) US MLDA age-21 mortality discontinuity."""
    df = pd.read_csv(csv_path).dropna(subset=["agecell", "all"])
    x = df["agecell"].to_numpy(dtype=float)
    y = df["all"].to_numpy(dtype=float)

    main = estimate_sharp_rdd(x, y, cutoff=21.0, bandwidth=1.5)
    bw_sens = [estimate_sharp_rdd(x, y, cutoff=21.0, bandwidth=bw) for bw in (0.75, 1.0, 1.5, 2.0)]
    # Placebo cutoffs where NO legal change occurs — should show null jump
    placebos = [
        estimate_sharp_rdd(x, y, cutoff=c, bandwidth=1.0)
        for c in (20.0, 22.0)
    ]
    return {
        "dataset": "Carpenter & Dobkin (2009) MLDA mortality (drinking.csv)",
        "outcome": "all-cause mortality rate per 100,000",
        "main_estimate": main,
        "bandwidth_sensitivity": bw_sens,
        "placebo_cutoffs": placebos,
        "points": [
            {"agecell": round(float(a), 4), "mortality_all": round(float(m), 3)}
            for a, m in zip(x, y, strict=True)
        ],
    }


def run_all_quasi_experiments() -> dict[str, Any]:
    """Download datasets (if missing) and execute DiD, Synthetic Control, and RDD analyses."""
    ensure_dirs()
    dl = download_quasi_datasets()
    qdir = DATA_RAW_DIR / "quasi"

    bb = pd.read_csv(qdir / "billboard_impact.csv")
    did_billboard = estimate_did_2x2(bb, outcome_col="deposits", treat_col="poa", post_col="jul")
    synth = run_synthetic_control_smoking(qdir / "smoking.csv")
    rdd = run_rdd_mlda(qdir / "drinking.csv")

    results = {
        "downloads": {k: {"sha256": v["sha256"], "bytes": v["bytes"]} for k, v in dl.items()},
        "did_billboard": {
            "dataset": "Porto Alegre billboard geo-experiment (billboard_impact.csv)",
            "outcome": "deposits",
            **did_billboard,
        },
        "synthetic_control_prop99": synth,
        "rdd_mlda_age21": rdd,
    }
    out_path = RESULTS_DIR / "quasi_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
