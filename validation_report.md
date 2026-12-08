# Model validation report: tabular deep-learning PD model

Champion: PyTorch MLP with categorical embeddings. Benchmarks: logistic regression, XGBoost.
Data: synthetic credit sample (dev / holdout test / drifted out-of-time).

## 1. Discrimination and calibration

| model | sample | AUC | Gini | KS | Brier | ECE |
|---|---|---|---|---|---|---|
| tabular_mlp | test | 0.666 | 0.332 | 0.237 | 0.1071 | 0.0129 |
| tabular_mlp | OOT | 0.674 | 0.347 | 0.249 | 0.1310 | 0.0207 |
| logistic | test | 0.684 | 0.367 | 0.263 | 0.1056 | 0.0082 |
| logistic | OOT | 0.684 | 0.367 | 0.260 | 0.1300 | 0.0138 |
| xgboost | test | 0.664 | 0.328 | 0.250 | 0.1075 | 0.0154 |
| xgboost | OOT | 0.669 | 0.338 | 0.247 | 0.1323 | 0.0210 |

## 2. Champion vs benchmarks (paired bootstrap, test sample)

- MLP − logistic: ΔAUC -0.0181 (95% CI -0.0274 to -0.0089) → benchmark better
- MLP − xgboost: ΔAUC +0.0014 (95% CI -0.0095 to +0.0116) → no significant difference

## 3. Stability (PSI dev → OOT; >0.10 review, >0.25 significant)

| variable | PSI | flag |
|---|---|---|
| age | 0.002 | PASS |
| income | 0.090 | PASS |
| utilization | 0.606 | REVIEW |
| months_on_book | 0.002 | PASS |
| num_delinq_12m | 0.033 | PASS |
| debt_to_income | 0.002 | PASS |
| score | 0.172 | REVIEW |

## 4. Robustness (5% Gaussian noise on numeric inputs)

- AUC drop: 0.0008 (PASS)
- Mean |score change|: 0.0027

## 5. Explainability (permutation importance, ΔAUC)

| feature | MLP | XGBoost |
|---|---|---|
| num_delinq_12m | 0.0524 | 0.0521 |
| utilization | 0.0453 | 0.0465 |
| product | 0.0385 | 0.0423 |
| months_on_book | 0.0237 | 0.0277 |
| debt_to_income | 0.0073 | 0.0007 |
| income | 0.0040 | 0.0120 |
| region | 0.0029 | 0.0005 |
| age | -0.0012 | -0.0026 |

Rank agreement MLP vs XGBoost (Spearman): 0.98 (PASS)

## 6. Segment performance (test, by product)

| product   |    n |   bad_rate |   avg_pd |   auc |
|:----------|-----:|-----------:|---------:|------:|
| auto      |  987 |      0.101 |    0.115 | 0.695 |
| card      | 2273 |      0.154 |    0.151 | 0.645 |
| loc       |  985 |      0.141 |    0.163 | 0.628 |
| mortgage  |  755 |      0.069 |    0.087 | 0.615 |
