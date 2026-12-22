"""Experiment trust & randomization audit: SRM, covariate balance (SMD), non-compliance, skew."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from causalaudit.config import DATA_PROCESSED_DIR, RESULTS_DIR, ensure_dirs


def srm_chi_square(
    observed_counts: dict[str, int],
    expected_probs: dict[str, float],
    alpha: float = 0.001,
) -> dict[str, Any]:
    """Run chi-square goodness-of-fit Sample Ratio Mismatch (SRM) test."""
    arms = list(expected_probs.keys())
    obs = np.array([observed_counts.get(a, 0) for a in arms], dtype=float)
    total = float(obs.sum())
    if total <= 0:
        raise ValueError("Total observed count must be positive")

    probs = np.array([expected_probs[a] for a in arms], dtype=float)
    probs = probs / probs.sum()
    expected = total * probs

    chi2_stat, p_value = stats.chisquare(f_obs=obs, f_exp=expected)
    passed = bool(p_value >= alpha)
    return {
        "arms": arms,
        "observed_counts": {a: int(obs[i]) for i, a in enumerate(arms)},
        "observed_shares": {a: round(float(obs[i] / total), 6) for i, a in enumerate(arms)},
        "expected_shares": {a: round(float(probs[i]), 6) for i, a in enumerate(arms)},
        "total_n": int(total),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": float(p_value),
        "alpha": alpha,
        "srm_detected": not passed,
        "status": "PASS" if passed else "FAIL",
    }


def compute_smd(
    mean_treat: float,
    mean_ctrl: float,
    var_treat: float,
    var_ctrl: float,
) -> float:
    """Compute standardized mean difference (Cohen's d pooled variance)."""
    denom = math.sqrt(0.5 * (var_treat + var_ctrl))
    if denom == 0.0:
        return 0.0
    return float((mean_treat - mean_ctrl) / denom)


def covariate_balance_from_df(
    df: pd.DataFrame,
    treatment_col: str,
    treat_val: Any,
    ctrl_val: Any,
    numeric_cols: list[str],
    smd_threshold: float = 0.10,
) -> dict[str, Any]:
    """Compute SMD balance table for numeric covariates between two arms."""
    t_df = df.loc[df[treatment_col] == treat_val]
    c_df = df.loc[df[treatment_col] == ctrl_val]
    rows = []
    for col in numeric_cols:
        mt = float(t_df[col].mean())
        mc = float(c_df[col].mean())
        vt = float(t_df[col].var(ddof=1))
        vc = float(c_df[col].var(ddof=1))
        smd = compute_smd(mt, mc, vt, vc)
        rows.append(
            {
                "feature": col,
                "mean_treat": round(mt, 6),
                "mean_ctrl": round(mc, 6),
                "diff": round(mt - mc, 6),
                "smd": round(smd, 6),
                "abs_smd": round(abs(smd), 6),
                "imbalanced": abs(smd) > smd_threshold,
            }
        )
    rows.sort(key=lambda r: r["abs_smd"], reverse=True)
    max_abs_smd = rows[0]["abs_smd"] if rows else 0.0
    return {
        "treat_arm": str(treat_val),
        "ctrl_arm": str(ctrl_val),
        "n_treat": int(len(t_df)),
        "n_ctrl": int(len(c_df)),
        "smd_threshold": smd_threshold,
        "max_abs_smd": max_abs_smd,
        "n_imbalanced": sum(1 for r in rows if r["imbalanced"]),
        "status": "PASS" if max_abs_smd <= smd_threshold else "WARN",
        "features": rows,
    }


def audit_criteo_parquet(parquet_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full-scale (~13.98M rows) trust audit on Criteo Uplift v2.1 using DuckDB."""
    c_cfg = cfg["datasets"]["criteo"]
    alpha = float(cfg["audit"]["srm_alpha"])
    smd_thr = float(cfg["audit"]["smd_threshold"])
    pq = str(parquet_path).replace("'", "''")

    con = duckdb.connect()
    try:
        arm_rows = con.execute(
            f"""
            SELECT treatment, COUNT(*), SUM(exposure), AVG(exposure), SUM(visit), AVG(visit), SUM(conversion), AVG(conversion)
            FROM read_parquet('{pq}')
            GROUP BY treatment ORDER BY treatment
            """
        ).fetchall()
        counts = {str(r[0]): int(r[1]) for r in arm_rows}
        # Test against documented ~85/15 split; also report exact binomial/chi2 caveat
        srm = srm_chi_square(
            counts,
            {"0": 1.0 - float(c_cfg["expected_treatment_prob"]), "1": float(c_cfg["expected_treatment_prob"])},
            alpha=alpha,
        )
        # Also test against 0.846 (exact published Criteo v2.1 ratio check is informational)
        srm["note"] = (
            "Criteo Uplift v2.1 is documented as approximately 85% treatment / 15% control. "
            "At ~14M rows, even a 0.004 deviation (e.g. 0.846 vs 0.850) produces a huge chi-square "
            "stat and tiny p-value — inspect absolute share delta alongside p-value."
        )

        # Compliance matrix (treatment x exposure)
        comp_rows = con.execute(
            f"""
            SELECT treatment, exposure, COUNT(*), AVG(visit), AVG(conversion)
            FROM read_parquet('{pq}')
            GROUP BY treatment, exposure ORDER BY treatment, exposure
            """
        ).fetchall()
        compliance = [
            {
                "treatment": int(r[0]),
                "exposure": int(r[1]),
                "n": int(r[2]),
                "visit_rate": round(float(r[3]), 6),
                "conversion_rate": round(float(r[4]), 6),
            }
            for r in comp_rows
        ]
        # Control-arm exposure check (one-sided vs two-sided non-compliance)
        ctrl_exposed = sum(r["n"] for r in compliance if r["treatment"] == 0 and r["exposure"] == 1)
        treat_exposed = sum(r["n"] for r in compliance if r["treatment"] == 1 and r["exposure"] == 1)
        treat_total = sum(r["n"] for r in compliance if r["treatment"] == 1)

        # Full-table exact SMD across all 12 covariates
        feats = c_cfg["features"]
        feat_rows = []
        for f in feats:
            mt, mc, vt, vc = con.execute(
                f"""
                SELECT
                    AVG(CASE WHEN treatment = 1 THEN "{f}" END),
                    AVG(CASE WHEN treatment = 0 THEN "{f}" END),
                    VAR_SAMP(CASE WHEN treatment = 1 THEN "{f}" END),
                    VAR_SAMP(CASE WHEN treatment = 0 THEN "{f}" END)
                FROM read_parquet('{pq}')
                """
            ).fetchone()
            smd = compute_smd(float(mt), float(mc), float(vt), float(vc))
            feat_rows.append(
                {
                    "feature": f,
                    "mean_treat": round(float(mt), 6),
                    "mean_ctrl": round(float(mc), 6),
                    "diff": round(float(mt - mc), 6),
                    "smd": round(smd, 6),
                    "abs_smd": round(abs(smd), 6),
                    "imbalanced": abs(smd) > smd_thr,
                }
            )
        feat_rows.sort(key=lambda r: r["abs_smd"], reverse=True)
        max_smd = feat_rows[0]["abs_smd"] if feat_rows else 0.0

        # Outcome integrity checks
        integrity = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                SUM(CASE WHEN treatment NOT IN (0, 1) THEN 1 ELSE 0 END) AS bad_treatment,
                SUM(CASE WHEN exposure NOT IN (0, 1) THEN 1 ELSE 0 END) AS bad_exposure,
                SUM(CASE WHEN visit = 0 AND conversion = 1 THEN 1 ELSE 0 END) AS conv_without_visit
            FROM read_parquet('{pq}')
            """
        ).fetchone()
    finally:
        con.close()

    return {
        "dataset": "criteo_uplift_v2.1",
        "total_rows": int(integrity[0]),
        "integrity": {
            "bad_treatment_values": int(integrity[1]),
            "bad_exposure_values": int(integrity[2]),
            "conversion_without_visit": int(integrity[3]),
        },
        "srm": srm,
        "arms": [
            {
                "treatment": int(r[0]),
                "n": int(r[1]),
                "exposure_count": int(r[2]),
                "exposure_rate": round(float(r[3]), 6),
                "visit_count": int(r[4]),
                "visit_rate": round(float(r[5]), 6),
                "conversion_count": int(r[6]),
                "conversion_rate": round(float(r[7]), 6),
            }
            for r in arm_rows
        ],
        "non_compliance": {
            "ctrl_exposed_count": int(ctrl_exposed),
            "one_sided_noncompliance": bool(ctrl_exposed == 0),
            "treat_exposure_rate": round(float(treat_exposed / max(treat_total, 1)), 6),
            "matrix": compliance,
        },
        "balance": {
            "smd_threshold": smd_thr,
            "max_abs_smd": max_smd,
            "n_imbalanced": sum(1 for r in feat_rows if r["imbalanced"]),
            "status": "PASS" if max_smd <= smd_thr else "WARN",
            "features": feat_rows,
        },
    }


def audit_hillstrom_parquet(parquet_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run trust, balance, and zero-inflation audit on Hillstrom 3-arm RCT."""
    h_cfg = cfg["datasets"]["hillstrom"]
    alpha = float(cfg["audit"]["srm_alpha"])
    smd_thr = float(cfg["audit"]["smd_threshold"])
    df = pd.read_parquet(parquet_path)

    obs_counts = {str(k): int(v) for k, v in df["segment"].value_counts().items()}
    srm = srm_chi_square(obs_counts, h_cfg["expected_arms"], alpha=alpha)

    num_covs = ["recency", "history", "mens", "womens", "newbie"]
    # Check both treatment arms against No E-Mail control
    bal_mens = covariate_balance_from_df(df, "segment", "Mens E-Mail", "No E-Mail", num_covs, smd_thr)
    bal_womens = covariate_balance_from_df(df, "segment", "Womens E-Mail", "No E-Mail", num_covs, smd_thr)

    # Zero-inflation and skew diagnostics on spend
    spend = df["spend"].to_numpy(dtype=float)
    pos_spend = spend[spend > 0]
    spend_diag = {
        "pct_zero": round(float(np.mean(spend == 0.0)), 6),
        "n_buyers": int(len(pos_spend)),
        "mean_all": round(float(np.mean(spend)), 4),
        "std_all": round(float(np.std(spend, ddof=1)), 4),
        "skewness_all": round(float(stats.skew(spend)), 2),
        "kurtosis_all": round(float(stats.kurtosis(spend)), 2),
        "p99_all": round(float(np.quantile(spend, 0.99)), 2),
        "p999_all": round(float(np.quantile(spend, 0.999)), 2),
        "max_all": round(float(np.max(spend)), 2),
        "mean_buyers": round(float(np.mean(pos_spend)), 4) if len(pos_spend) else 0.0,
        "median_buyers": round(float(np.median(pos_spend)), 4) if len(pos_spend) else 0.0,
    }

    arms = []
    for seg, g in df.groupby("segment", sort=True):
        arms.append(
            {
                "segment": str(seg),
                "n": int(len(g)),
                "visit_rate": round(float(g["visit"].mean()), 6),
                "conversion_rate": round(float(g["conversion"].mean()), 6),
                "mean_spend": round(float(g["spend"].mean()), 4),
                "std_spend": round(float(g["spend"].std(ddof=1)), 4),
                "n_buyers": int((g["spend"] > 0).sum()),
            }
        )

    return {
        "dataset": "hillstrom_minethatdata",
        "total_rows": int(len(df)),
        "srm": srm,
        "arms": arms,
        "balance": {
            "mens_vs_control": bal_mens,
            "womens_vs_control": bal_womens,
        },
        "spend_diagnostics": spend_diag,
    }


def run_all_audits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run audit suites on both processed datasets and persist JSON."""
    ensure_dirs()
    c_pq = DATA_PROCESSED_DIR / cfg["datasets"]["criteo"]["parquet_filename"]
    h_pq = DATA_PROCESSED_DIR / cfg["datasets"]["hillstrom"]["parquet_filename"]
    results = {
        "criteo": audit_criteo_parquet(c_pq, cfg),
        "hillstrom": audit_hillstrom_parquet(h_pq, cfg),
    }
    out_path = RESULTS_DIR / "audit_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
