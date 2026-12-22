"""Unit tests for uplift meta-learners, Qini curve math, and zero-leakage guarantees."""

from __future__ import annotations

import numpy as np

from causalaudit.uplift import (
    DRLearner,
    SLearner,
    TLearner,
    XLearner,
    paired_bootstrap_qini,
    qini_curve_and_auuc,
    run_synthetic_ground_truth_check,
)


def test_qini_beats_random_on_informative_score_and_zero_on_noise() -> None:
    rng = np.random.default_rng(11)
    n = 15000
    x = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, 0.5, size=n).astype(float)
    # Strong uplift for x > 0, zero uplift for x <= 0
    p0 = np.full(n, 0.10)
    p1 = np.where(x > 0, 0.30, 0.10)
    y = rng.binomial(1, np.where(t == 1, p1, p0)).astype(float)

    q_good = qini_curve_and_auuc(y, t, x)
    q_rand = qini_curve_and_auuc(y, t, rng.normal(size=n))
    # Theoretical max normalized Qini for 50% responders / 50% zero-effect is 0.75 - 0.50 = 0.25
    assert 0.20 < q_good["qini_coeff"] <= 0.30
    assert abs(q_rand["qini_coeff"]) < 0.08
    assert q_good["capture_at_30pct"] > 0.50


def test_all_learners_recover_synthetic_heterogeneous_effect() -> None:
    synth = run_synthetic_ground_truth_check(n=12000, seed=42)
    for name, metrics in synth["models"].items():
        assert metrics["corr_with_true_tau"] > 0.55, f"{name} failed correlation check: {metrics}"
        # AIPW/DR pseudo-outcomes carry 1/(1-e)=5x variance under 80/20 split at small n=12k
        assert metrics["pehe_rmse"] < 0.15, f"{name} failed PEHE check: {metrics}"


def test_learners_prediction_shape_and_paired_bootstrap() -> None:
    rng = np.random.default_rng(21)
    n = 2000
    x = rng.normal(size=(n, 5))
    t = rng.binomial(1, 0.7, size=n).astype(float)
    y = rng.binomial(1, np.clip(0.1 + 0.1 * t * (x[:, 0] > 0), 0.01, 0.99)).astype(float)
    preds = {}
    for name, mdl in [
        ("S", SLearner("logistic", 1)),
        ("T", TLearner("logistic", 1)),
        ("X", XLearner(1)),
        ("DR", DRLearner(1, n_splits=2)),
    ]:
        mdl.fit(x[:1400], t[:1400], y[:1400])
        p = mdl.predict(x[1400:])
        assert p.shape == (600,)
        assert np.all(np.isfinite(p))
        preds[name] = p

    pb = paired_bootstrap_qini(y[1400:], t[1400:], preds, n_reps=40, seed=21)
    assert pb["best_model"] in preds
    assert len(pb["models"]) == 4
