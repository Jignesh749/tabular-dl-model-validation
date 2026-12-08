"""Independent model-validation tests for tabular models.

Discrimination, calibration, benchmark comparison with bootstrap CIs, population
and score stability (PSI), robustness to input noise, explainability agreement and
segment-level performance. Each test returns numbers plus a PASS/REVIEW flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

from data import NUM, CAT


def ks_stat(y, p):
    order = np.argsort(p)
    y = np.asarray(y)[order]
    cum_bad = np.cumsum(y) / y.sum()
    cum_good = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def ece(y, p, bins=10):
    """Expected calibration error over equal-frequency bins."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((d.n * (d.y - d.p).abs()).sum() / d.n.sum())


def discrimination(y, p):
    return {"auc": float(roc_auc_score(y, p)), "gini": float(2 * roc_auc_score(y, p) - 1),
            "ks": ks_stat(y, p), "brier": float(brier_score_loss(y, p)), "ece": ece(y, p)}


def bootstrap_auc_diff(y, p_a, p_b, n_boot=300, seed=0):
    """CI for AUC(a) - AUC(b) on the same sample (paired bootstrap)."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(np.mean(diffs)), "ci_low": float(lo), "ci_high": float(hi)}


def psi(expected, actual, bins=10):
    """Population stability index using dev-sample quantile bins."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def stability(dev, oot, p_dev, p_oot):
    rows = {f: psi(dev[f], oot[f]) for f in NUM}
    rows["score"] = psi(p_dev, p_oot)
    return pd.Series(rows, name="psi")


def robustness(model, df, y, noise=0.05, seed=0):
    """AUC drop and mean |score change| when numeric inputs get small Gaussian noise."""
    rng = np.random.default_rng(seed)
    noisy = df.copy()
    for f in NUM:
        noisy[f] = noisy[f] + rng.normal(0, noise * df[f].std(), len(df))
    noisy["num_delinq_12m"] = noisy["num_delinq_12m"].round().clip(lower=0)
    noisy["income"] = noisy["income"].clip(lower=1000)
    p0, p1 = model.predict_proba(df), model.predict_proba(noisy)
    return {"auc_drop": float(roc_auc_score(y, p0) - roc_auc_score(y, p1)),
            "mean_abs_score_change": float(np.mean(np.abs(p1 - p0)))}


def permutation_importance(model, df, y, seed=0):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(df))
    out = {}
    for f in NUM + CAT:
        shuffled = df.copy()
        shuffled[f] = rng.permutation(shuffled[f].values)
        out[f] = base - roc_auc_score(y, model.predict_proba(shuffled))
    return pd.Series(out, name=model.name).sort_values(ascending=False)


def segment_performance(df, y, p, by="product"):
    d = pd.DataFrame({"seg": df[by].values, "y": np.asarray(y), "p": p})
    rows = []
    for s, g in d.groupby("seg"):
        if g.y.nunique() < 2:
            continue
        rows.append({by: s, "n": len(g), "bad_rate": g.y.mean(), "avg_pd": g.p.mean(),
                     "auc": roc_auc_score(g.y, g.p)})
    return pd.DataFrame(rows).set_index(by)


def flag(value, threshold, higher_is_bad=True):
    bad = value > threshold if higher_is_bad else value < threshold
    return "REVIEW" if bad else "PASS"
