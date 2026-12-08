"""Validate a tabular deep-learning PD model against benchmarks and write a report."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from data import make_data
from models import MLPModel, benchmarks
from validation import (discrimination, bootstrap_auc_diff, stability, robustness,
                        permutation_importance, segment_performance, flag)


def main(n=20000, out="validation_report.md"):
    dev = make_data(n, seed=1)
    test = make_data(n // 4, seed=2)
    oot = make_data(n // 4, seed=3, drift=1.0)

    champ = MLPModel().fit(dev, dev.default)
    models = [champ] + [m.fit(dev, dev.default) for m in benchmarks()]
    preds = {m.name: (m.predict_proba(test), m.predict_proba(oot)) for m in models}

    lines = ["# Model validation report: tabular deep-learning PD model", "",
             "Champion: PyTorch MLP with categorical embeddings. Benchmarks: logistic regression, XGBoost.",
             "Data: synthetic credit sample (dev / holdout test / drifted out-of-time).", ""]

    lines += ["## 1. Discrimination and calibration", "", "| model | sample | AUC | Gini | KS | Brier | ECE |", "|---|---|---|---|---|---|---|"]
    for name, (pt, po) in preds.items():
        for lab, y, p in [("test", test.default, pt), ("OOT", oot.default, po)]:
            d = discrimination(y, p)
            lines.append(f"| {name} | {lab} | {d['auc']:.3f} | {d['gini']:.3f} | {d['ks']:.3f} | {d['brier']:.4f} | {d['ece']:.4f} |")

    lines += ["", "## 2. Champion vs benchmarks (paired bootstrap, test sample)", ""]
    for b in ["logistic", "xgboost"]:
        r = bootstrap_auc_diff(test.default, preds["tabular_mlp"][0], preds[b][0])
        verdict = "champion better" if r["ci_low"] > 0 else ("benchmark better" if r["ci_high"] < 0 else "no significant difference")
        lines.append(f"- MLP − {b}: ΔAUC {r['diff']:+.4f} (95% CI {r['ci_low']:+.4f} to {r['ci_high']:+.4f}) → {verdict}")

    st = stability(dev, oot, champ.predict_proba(dev), preds["tabular_mlp"][1])
    lines += ["", "## 3. Stability (PSI dev → OOT; >0.10 review, >0.25 significant)", "", "| variable | PSI | flag |", "|---|---|---|"]
    lines += [f"| {k} | {v:.3f} | {flag(v, 0.10)} |" for k, v in st.items()]

    rb = robustness(champ, test, test.default)
    lines += ["", "## 4. Robustness (5% Gaussian noise on numeric inputs)", "",
              f"- AUC drop: {rb['auc_drop']:.4f} ({flag(rb['auc_drop'], 0.01)})",
              f"- Mean |score change|: {rb['mean_abs_score_change']:.4f}"]

    imp_m = permutation_importance(champ, test, test.default)
    imp_x = permutation_importance(models[2], test, test.default)
    rho = spearmanr(imp_m.reindex(imp_x.index), imp_x).statistic
    lines += ["", "## 5. Explainability (permutation importance, ΔAUC)", "", "| feature | MLP | XGBoost |", "|---|---|---|"]
    lines += [f"| {f} | {imp_m[f]:.4f} | {imp_x[f]:.4f} |" for f in imp_m.index]
    lines += ["", f"Rank agreement MLP vs XGBoost (Spearman): {rho:.2f} ({flag(rho, 0.7, higher_is_bad=False)})"]

    seg = segment_performance(test, test.default, preds["tabular_mlp"][0])
    lines += ["", "## 6. Segment performance (test, by product)", "", seg.round(3).to_markdown()]

    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
