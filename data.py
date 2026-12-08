"""Synthetic credit-default data with an out-of-time (OOT) sample that drifts.

No real customer data. Two periods: development (dev) and OOT, where income and
utilization shift so stability tests have something to find.
"""
import numpy as np
import pandas as pd

NUM = ["age", "income", "utilization", "months_on_book", "num_delinq_12m", "debt_to_income"]
CAT = ["product", "region"]


def make_data(n=20000, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(19, 80, n),
        "income": rng.lognormal(10.9 - 0.15 * drift, 0.5, n),
        "utilization": np.clip(rng.beta(2, 5, n) + 0.08 * drift, 0, 1.2),
        "months_on_book": rng.integers(1, 240, n),
        "num_delinq_12m": rng.poisson(0.3 + 0.1 * drift, n),
        "debt_to_income": np.clip(rng.normal(0.35, 0.15, n), 0, 1.5),
        "product": rng.choice(["card", "loc", "auto", "mortgage"], n, p=[.45, .2, .2, .15]),
        "region": rng.choice(["ON", "QC", "BC", "AB", "ATL"], n),
    })
    prod_eff = df["product"].map({"card": .4, "loc": .3, "auto": 0, "mortgage": -.6})
    logit = (-3.0 + 2.2 * df.utilization + 0.55 * df.num_delinq_12m
             + 1.4 * df.debt_to_income - 0.35 * np.log(df.income / 50000)
             - 0.004 * df.months_on_book + prod_eff
             + 1.2 * (df.utilization > 0.8) * (df.num_delinq_12m > 0))   # interaction
    p = 1 / (1 + np.exp(-logit))
    df["default"] = (rng.random(n) < p).astype(int)
    return df
