"""Pure-stdlib models: L2 logistic regression (batch GD) + ridge regression.

No numpy/sklearn dependency, so the same code runs in a Kaggle notebook,
on a laptop, and (via exported coefficients) in the browser. That is a
deliberate Budget-Deployment choice: inference is a dot product.
"""
from __future__ import annotations

import math
import random


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


def _mean_std(X):
    n, d = len(X), len(X[0])
    mean = [sum(r[j] for r in X) / n for j in range(d)]
    std = []
    for j in range(d):
        var = sum((r[j] - mean[j]) ** 2 for r in X) / n
        std.append(math.sqrt(var) or 1.0)
    return mean, std


def _standardize(X, mean, std):
    return [[(r[j] - mean[j]) / std[j] for j in range(len(r))] for r in X]


class LogisticModel:
    def __init__(self, feature_names):
        self.feature_names = list(feature_names)
        self.mean = self.std = self.coef = None
        self.intercept = 0.0

    def fit(self, X, y, l2=1.0, lr=0.35, epochs=260):
        self.mean, self.std = _mean_std(X)
        Z = _standardize(X, self.mean, self.std)
        n, d = len(Z), len(Z[0])
        w = [0.0] * d
        b = math.log((sum(y) + 0.5) / (n - sum(y) + 0.5))
        for epoch in range(epochs):
            step = lr / (1.0 + epoch * 0.012)
            gw, gb = [0.0] * d, 0.0
            for zi, yi in zip(Z, y):
                p = sigmoid(b + sum(wj * zj for wj, zj in zip(w, zi)))
                err = p - yi
                gb += err
                for j in range(d):
                    gw[j] += err * zi[j]
            for j in range(d):
                w[j] -= step * (gw[j] / n + l2 * w[j] / n)
            b -= step * gb / n
        self.coef, self.intercept = w, b
        return self

    def predict_one(self, x) -> float:
        z = self.intercept + sum(
            w * (xj - m) / s for w, xj, m, s in zip(self.coef, x, self.mean, self.std))
        return sigmoid(z)

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def contributions(self, x):
        """Per-feature log-odds contributions, for explainability UI."""
        out = [(name, w * (xj - m) / s) for name, w, xj, m, s
               in zip(self.feature_names, self.coef, x, self.mean, self.std)]
        return sorted(out, key=lambda t: -abs(t[1]))

    def to_dict(self):
        return {"type": "logistic", "features": self.feature_names,
                "mean": self.mean, "std": self.std, "coef": self.coef,
                "intercept": self.intercept}


class RidgeModel:
    """Closed-form ridge via normal equations + Gaussian elimination."""

    def __init__(self, feature_names):
        self.feature_names = list(feature_names)
        self.mean = self.std = self.coef = None
        self.intercept = 0.0

    def fit(self, X, y, lam=8.0):
        self.mean, self.std = _mean_std(X)
        Z = _standardize(X, self.mean, self.std)
        n, d = len(Z), len(Z[0])
        self.intercept = sum(y) / n
        yc = [v - self.intercept for v in y]
        A = [[sum(Z[i][a] * Z[i][b] for i in range(n)) + (lam if a == b else 0.0)
              for b in range(d)] for a in range(d)]
        rhs = [sum(Z[i][a] * yc[i] for i in range(n)) for a in range(d)]
        self.coef = _solve(A, rhs)
        return self

    def predict_one(self, x) -> float:
        return self.intercept + sum(
            w * (xj - m) / s for w, xj, m, s in zip(self.coef, x, self.mean, self.std))

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def to_dict(self):
        return {"type": "ridge", "features": self.feature_names,
                "mean": self.mean, "std": self.std, "coef": self.coef,
                "intercept": self.intercept}


def _solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            raise ValueError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col:
                factor = M[r][col] / M[col][col]
                for cc in range(col, n + 1):
                    M[r][cc] -= factor * M[col][cc]
    return [M[i][n] / M[i][i] for i in range(n)]


# ---- metrics (no sklearn) -------------------------------------------------
def auc_score(y, p) -> float:
    pairs = sorted(zip(p, y))
    pos = sum(y); neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        rank_sum += avg_rank * sum(pairs[k][1] for k in range(i, j))
        i = j
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def log_loss(y, p) -> float:
    eps = 1e-12
    return -sum(yi * math.log(max(eps, pi)) + (1 - yi) * math.log(max(eps, 1 - pi))
                for yi, pi in zip(y, p)) / len(y)


def brier(y, p) -> float:
    return sum((pi - yi) ** 2 for yi, pi in zip(y, p)) / len(y)


def calibration(y, p, bins=10):
    out, ece = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, pi in enumerate(p) if lo <= pi < hi or (b == bins - 1 and pi == 1.0)]
        if not idx:
            continue
        mp = sum(p[i] for i in idx) / len(idx)
        my = sum(y[i] for i in idx) / len(idx)
        ece += len(idx) / len(y) * abs(mp - my)
        out.append({"bin": [lo, hi], "n": len(idx),
                    "mean_pred": round(mp, 4), "observed": round(my, 4)})
    return {"ece": round(ece, 4), "bins": out}


def stratified_split(rows, label_key, seed=42, test_frac=0.2, val_frac=0.15):
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(r[label_key], []).append(r)
    train, val, test = [], [], []
    for group in by.values():
        group = group[:]
        rng.shuffle(group)
        n_test = int(len(group) * test_frac)
        n_val = int(len(group) * val_frac)
        test += group[:n_test]; val += group[n_test:n_test + n_val]
        train += group[n_test + n_val:]
    for part in (train, val, test):
        rng.shuffle(part)
    return train, val, test


def permutation_importance(model, X, y, seed=3, repeats=2):
    base = auc_score(y, model.predict(X))
    rng = random.Random(seed)
    out = {}
    for j, name in enumerate(model.feature_names):
        drops = []
        for _ in range(repeats):
            Xp = [row[:] for row in X]
            col = [row[j] for row in Xp]
            rng.shuffle(col)
            for i, row in enumerate(Xp):
                row[j] = col[i]
            drops.append(base - auc_score(y, model.predict(Xp)))
        out[name] = round(sum(drops) / len(drops), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
