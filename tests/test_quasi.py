"""Unit tests for DiD, Synthetic Control, and Sharp RDD estimators on known synthetic DGPs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causalaudit.quasi import (
    estimate_did_2x2,
    estimate_sharp_rdd,
    solve_synthetic_control_weights,
)


def test_did_recovers_known_att() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    tr = rng.binomial(1, 0.5, size=n)
    po = rng.binomial(1, 0.5, size=n)
    # True baseline: treat +3, post +2, ATT = +4.5
    y = 10.0 + 3.0 * tr + 2.0 * po + 4.5 * tr * po + rng.normal(0.0, 1.0, size=n)
    res = estimate_did_2x2(pd.DataFrame({"y": y, "tr": tr, "po": po}), "y", "tr", "po")
    assert abs(res["att"] - 4.5) < 0.2
    assert res["ci_low"] < 4.5 < res["ci_high"]


def test_synthetic_control_weights_recover_convex_combo() -> None:
    rng = np.random.default_rng(2)
    donors = rng.normal(100.0, 10.0, size=(25, 5))
    true_w = np.array([0.6, 0.0, 0.4, 0.0, 0.0])
    treated = donors @ true_w
    est_w = solve_synthetic_control_weights(treated, donors)
    assert np.isclose(est_w.sum(), 1.0, atol=1e-6)
    assert np.all(est_w >= -1e-9)
    assert np.allclose(est_w, true_w, atol=1e-3)


def test_sharp_rdd_recovers_known_jump_and_null_placebo() -> None:
    rng = np.random.default_rng(3)
    x = np.linspace(18.0, 24.0, 300)
    # Smooth slope + true +8.0 jump at cutoff=21.0
    y = 50.0 + 2.0 * (x - 21.0) + 8.0 * (x >= 21.0) + rng.normal(0.0, 0.8, size=len(x))
    res = estimate_sharp_rdd(x, y, cutoff=21.0, bandwidth=1.5)
    assert abs(res["tau"] - 8.0) < 0.8
    assert res["p_value"] < 1e-10
    placebo = estimate_sharp_rdd(x, y, cutoff=19.5, bandwidth=1.0)
    assert abs(placebo["tau"]) < 1.0
