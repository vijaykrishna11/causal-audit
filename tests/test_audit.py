"""Unit tests for SRM, SMD balance, and schema audit checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causalaudit.audit import compute_smd, covariate_balance_from_df, srm_chi_square


def test_srm_passes_balanced_split() -> None:
    res = srm_chi_square({"ctrl": 5020, "treat": 4980}, {"ctrl": 0.5, "treat": 0.5}, alpha=0.001)
    assert res["status"] == "PASS"
    assert res["srm_detected"] is False
    assert res["p_value"] > 0.5


def test_srm_fails_broken_randomization() -> None:
    # Classic 52/48 bug at n=10,000 must fail SRM at alpha=0.001
    res = srm_chi_square({"ctrl": 4800, "treat": 5200}, {"ctrl": 0.5, "treat": 0.5}, alpha=0.001)
    assert res["status"] == "FAIL"
    assert res["srm_detected"] is True
    assert res["p_value"] < 0.001


def test_srm_three_arm_hillstrom_style() -> None:
    res = srm_chi_square(
        {"A": 21307, "B": 21387, "C": 21306},
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        alpha=0.001,
    )
    assert res["status"] == "PASS"


def test_smd_zero_and_known_shift() -> None:
    assert compute_smd(10.0, 10.0, 4.0, 4.0) == 0.0
    # Mean diff 0.5 with pooled variance 1.0 -> SMD = 0.5
    assert np.isclose(compute_smd(1.5, 1.0, 1.0, 1.0), 0.5)


def test_covariate_balance_flags_imbalance() -> None:
    rng = np.random.default_rng(7)
    n = 2000
    t = np.array([0] * (n // 2) + [1] * (n // 2))
    x_bal = rng.normal(0.0, 1.0, size=n)
    x_bad = rng.normal(0.0, 1.0, size=n) + 0.6 * t
    df = pd.DataFrame({"t": t, "x_bal": x_bal, "x_bad": x_bad})
    res = covariate_balance_from_df(df, "t", 1, 0, ["x_bal", "x_bad"], smd_threshold=0.10)
    assert res["status"] == "WARN"
    assert res["n_imbalanced"] == 1
    assert res["features"][0]["feature"] == "x_bad"
