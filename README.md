# tabular-dl-model-validation

An **independent model-validation toolkit for tabular deep-learning models**, shown on a
synthetic credit probability-of-default (PD) model. A PyTorch MLP with categorical
embeddings (the "champion") is challenged by logistic regression and XGBoost benchmarks,
then put through the tests a model-validation team runs before approving a model.

| # | Test | What it checks |
|---|---|---|
| 1 | Discrimination & calibration | AUC, Gini, KS, Brier score, expected calibration error (ECE) on holdout and out-of-time (OOT) samples |
| 2 | Benchmarking | paired-bootstrap confidence interval for the AUC gap between champion and each benchmark |
| 3 | Stability | population stability index (PSI) for every input and for the score, dev → OOT |
| 4 | Robustness | AUC drop and score movement when numeric inputs get small Gaussian noise |
| 5 | Explainability | permutation importance for the MLP and XGBoost, and how well their rankings agree |
| 6 | Segment performance | AUC, bad rate and average PD by product |

Every test returns numbers plus a PASS / REVIEW flag, and `run_validation.py` writes
`validation_report.md`.

## Findings on the synthetic data (seed-fixed)

- **The deep-learning champion does not beat a simple benchmark**: logistic regression has a
  higher test AUC (0.684 vs 0.666, 95% CI of the gap −0.027 to −0.009). The MLP is level
  with XGBoost. A validator would ask the developer to justify the added complexity.
- **Calibration is acceptable** (ECE ≈ 0.01–0.02) but worsens on the drifted OOT sample.
- **Stability flags**: utilization shifts strongly in OOT (PSI 0.61) and the score PSI is 0.17,
  so the model needs monitoring and possibly recalibration.
- **Robust to small input noise** (AUC drop < 0.001).
- **Explanations agree**: MLP and XGBoost rank features almost identically (Spearman 0.98),
  led by recent delinquencies and utilization.

## Run it

```bash
pip install -r requirements.txt
python run_validation.py     # trains models, writes validation_report.md (~10 s on CPU)
pytest -q                    # 5 tests
```

## Files

- `data.py` – synthetic credit data with a drifted out-of-time sample (no real data)
- `models.py` – PyTorch tabular MLP with embeddings, logistic and XGBoost benchmarks, leakage-safe preprocessing
- `validation.py` – the validation tests
- `run_validation.py` – end-to-end validation run and report
- `test_validation.py` – pytest suite

MIT licensed.
