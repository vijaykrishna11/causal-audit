"""Unit tests for causal inference estimators, variance reduction, IV, and sequential tests."""

from __future__ import annotations

import numpy as np

from causalaudit.inference import (
    benjamini_hochberg,
    bootstrap_diff_in_means,
    cupac_crossfit_adjustment,
    difference_in_means_welch,
    holm_bonferroni,
    lin_regression_adjustment,
    simulate_aa_peeking_vs_msprt,
    wald_iv_from_sufficient_stats,
    wald_iv_late,
)


def test_welch_and_bootstrap_recover_known_ate() -> None:
    rng = np.random.default_rng(123)
    yc = rng.normal(10.0, 2.0, size=5000)
    yt = rng.normal(10.5, 2.0, size=5000)
    w = difference_in_means_welch(yt, yc)
    b = bootstrap_diff_in_means(yt, yc, n_reps=300, seed=123)
    assert 0.35 < w["ate"] < 0.65
    assert w["ci_low"] < 0.5 < w["ci_high"]
    assert b["ci_low"] < 0.5 < b["ci_high"]


def test_lin_and_cupac_reduce_variance() -> None:
    rng = np.random.default_rng(42)
    n = 6000
    x = rng.normal(0.0, 1.0, size=(n, 4))
    t = rng.binomial(1, 0.5, size=n).astype(float)
    # Strong prognostic covariates so regression adjustment must shrink variance heavily
    y = 2.0 + 0.3 * t + 3.0 * x[:, 0] - 2.0 * x[:, 1] + rng.normal(0.0, 1.0, size=n)

    lin = lin_regression_adjustment(y, t, x)
    cup = cupac_crossfit_adjustment(y, t, x, n_splits=5, seed=42)
    assert lin["variance_reduction_pct"] > 80.0
    assert cup["measured_variance_reduction_pct"] > 80.0
    assert abs(lin["ate"] - 0.3) < 0.08
    assert abs(cup["ate"] - 0.3) < 0.08


def test_wald_iv_recovers_true_late_and_matches_sql_moments() -> None:
    rng = np.random.default_rng(99)
    n = 40000
    z = rng.binomial(1, 0.5, size=n).astype(float)
    # One-sided non-compliance: only 40% of treated are actually exposed
    d = np.where(z == 1, rng.binomial(1, 0.40, size=n), 0).astype(float)
    # True causal effect of exposure D on Y is +0.20 (so ITT should be ~0.08)
    y = 0.10 + 0.20 * d + rng.normal(0.0, 0.5, size=n)

    iv = wald_iv_late(y, d, z)
    assert abs(iv["first_stage_compliance"] - 0.40) < 0.02
    assert abs(iv["itt_y"] - 0.08) < 0.02
    assert abs(iv["late_iv"] - 0.20) < 0.04
    assert iv["first_stage_f_stat"] > 1000.0

    # Verify sufficient-stats version matches raw-array version identically
    m1, m0 = z == 1, z == 0
    iv_ss = wald_iv_from_sufficient_stats(
        n1=int(m1.sum()), n0=int(m0.sum()),
        sum_y1=float(y[m1].sum()), sum_y0=float(y[m0].sum()),
        sum_d1=float(d[m1].sum()), sum_d0=float(d[m0].sum()),
        sum_y1_sq=float((y[m1] ** 2).sum()), sum_y0_sq=float((y[m0] ** 2).sum()),
        sum_d1_sq=float((d[m1] ** 2).sum()), sum_d0_sq=float((d[m0] ** 2).sum()),
        sum_yd1=float((y[m1] * d[m1]).sum()), sum_yd0=float((y[m0] * d[m0]).sum()),
    )
    assert np.isclose(iv_ss["late_iv"], iv["late_iv"], atol=1e-9)
    assert np.isclose(iv_ss["late_se"], iv["late_se"], atol=1e-9)


def test_multiple_testing_corrections() -> None:
    pvals = [0.001, 0.02, 0.04, 0.20]
    holm = holm_bonferroni(pvals, alpha=0.05)
    bh = benjamini_hochberg(pvals, alpha=0.05)
    assert holm[0]["reject"] is True
    assert holm[1]["reject"] is False  # 0.02 * 3 = 0.06 > 0.05
    assert bh[0]["reject"] is True
    assert bh[1]["reject"] is True  # 0.02 * 4 / 2 = 0.04 < 0.05
    assert holm[3]["reject"] is False
    assert bh[3]["reject"] is False


def test_sequential_aa_peeking_inflates_naive_fpr_while_msprt_holds() -> None:
    res = simulate_aa_peeking_vs_msprt(
        n_experiments=200,
        n_per_arm=2000,
        n_looks=15,
        alpha=0.05,
        tau=0.05,
        base_rate=0.05,
        seed=7,
    )
    assert res["final_naive_fpr"] > 0.12
    assert res["final_msprt_fpr"] <= 0.06
