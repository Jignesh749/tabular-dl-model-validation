import numpy as np
from data import make_data
from models import MLPModel, benchmarks
from validation import ks_stat, ece, psi, bootstrap_auc_diff, discrimination, robustness


def test_ks_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    assert ks_stat(y, np.linspace(0, 1, 100)) == 1.0
    rng = np.random.default_rng(0)
    assert ks_stat(rng.integers(0, 2, 5000), rng.random(5000)) < 0.06


def test_psi_zero_for_same_and_positive_for_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000)
    assert psi(a, a) < 1e-9
    assert psi(a, a + 0.5) > 0.1


def test_ece_small_when_calibrated():
    rng = np.random.default_rng(2)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert ece(y, p) < 0.02


def test_drifted_oot_has_shifted_income():
    dev, oot = make_data(4000, seed=1), make_data(4000, seed=3, drift=1.0)
    assert psi(dev.income, oot.income) > 0.05


def test_models_learn_signal():
    dev, test = make_data(4000, seed=1), make_data(2000, seed=2)
    mlp = MLPModel(epochs=5).fit(dev, dev.default)
    xgb = benchmarks()[1].fit(dev, dev.default)
    assert discrimination(test.default, mlp.predict_proba(test))["auc"] > 0.65
    r = bootstrap_auc_diff(test.default, mlp.predict_proba(test), xgb.predict_proba(test), n_boot=50)
    assert r["ci_low"] <= r["diff"] <= r["ci_high"]
    assert robustness(mlp, test, test.default)["auc_drop"] < 0.05
