"""Champion tabular deep-learning model (PyTorch MLP with categorical embeddings)
plus benchmark models (logistic regression, XGBoost) used as challengers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data import NUM, CAT


class Prep:
    """Fit on dev only; apply to any sample (prevents leakage)."""
    def fit(self, df):
        self.scaler = StandardScaler().fit(self._num(df))
        self.vocab = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].unique()))} for c in CAT}
        return self

    @staticmethod
    def _num(df):
        x = df[NUM].astype(float).copy()
        x["income"] = np.log(x["income"])
        return x.values

    def transform(self, df):
        xn = self.scaler.transform(self._num(df)).astype(np.float32)
        xc = np.stack([df[c].map(self.vocab[c]).fillna(0).astype(int).values for c in CAT], 1)
        return xn, xc

    def onehot(self, df):
        xn, _ = self.transform(df)
        dummies = pd.get_dummies(df[CAT].astype("category").apply(
            lambda s: s.cat.set_categories(sorted(self.vocab[s.name]))), dtype=float)
        return np.hstack([xn, dummies.values])


class TabMLP(nn.Module):
    def __init__(self, n_num, cards, emb_dim=4, hidden=(64, 32), dropout=0.1):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c + 1, emb_dim) for c in cards])
        layers, d = [], n_num + emb_dim * len(cards)
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xn, xc):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        return self.net(torch.cat([xn] + e, 1)).squeeze(1)


class MLPModel:
    name = "tabular_mlp"

    def __init__(self, epochs=15, lr=2e-3, seed=0):
        self.epochs, self.lr, self.seed = epochs, lr, seed

    def fit(self, df, y):
        torch.manual_seed(self.seed)
        self.prep = Prep().fit(df)
        xn, xc = self.prep.transform(df)
        cards = [len(self.prep.vocab[c]) for c in CAT]
        self.net = TabMLP(xn.shape[1], cards)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        xn_t, xc_t = torch.tensor(xn), torch.tensor(xc)
        y_t = torch.tensor(np.asarray(y), dtype=torch.float32)
        lossf = nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(y_t), generator=g)
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                loss = lossf(self.net(xn_t[b], xc_t[b]), y_t[b])
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, df):
        self.net.eval()
        xn, xc = self.prep.transform(df)
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor(xn), torch.tensor(xc))).numpy()


class SkModel:
    def __init__(self, name, est):
        self.name, self.est = name, est

    def fit(self, df, y):
        self.prep = Prep().fit(df)
        self.est.fit(self.prep.onehot(df), y)
        return self

    def predict_proba(self, df):
        return self.est.predict_proba(self.prep.onehot(df))[:, 1]


def benchmarks(seed=0):
    return [SkModel("logistic", LogisticRegression(max_iter=1000)),
            SkModel("xgboost", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                             subsample=0.8, colsample_bytree=0.8,
                                             random_state=seed, eval_metric="logloss"))]
