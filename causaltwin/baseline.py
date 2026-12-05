"""The naive ML baseline: what most "predictive maintenance" AI does.

A gradient-boosted classifier predicts failure from every sensor. It is a
good *predictor*. But ask it "what if I damp the vibration?" and it just
edits one input column and re-predicts -- it has no idea vibration is a
symptom. That is the correlation trap we want to show.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .simulator import OBS


def future_failure(fail: np.ndarray, horizon: int) -> np.ndarray:
    """y_t = 1 if any failure in (t, t+horizon]."""
    c = np.r_[0, np.cumsum(fail)]
    n = len(fail)
    idx = np.arange(n)
    hi = np.minimum(idx + horizon, n - 1)
    return (c[hi + 1] - c[idx + 1] > 0).astype(int)


class NaiveML:
    """Classifier for 'failure within the next `horizon` minutes' from all sensors."""

    def __init__(self, data: pd.DataFrame, horizon: int = 60, seed: int = 0):
        self.horizon = horizon
        X = data[OBS].values[:-horizon]
        y = future_failure(data["failure"].values, horizon)[:-horizon]
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                    max_leaf_nodes=15, random_state=seed)
        self.model.fit(X, y)
        imp = self._importance(X, y)
        self.importance = pd.Series(imp, index=OBS).sort_values(ascending=False)

    def _importance(self, X, y, seed=0):
        """Permutation importance on log-loss (cheap, model-agnostic)."""
        rng = np.random.default_rng(seed)
        base = self._logloss(X, y)
        out = []
        for j in range(X.shape[1]):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            out.append(self._logloss(Xp, y) - base)
        return np.array(out)

    def _logloss(self, X, y):
        p = np.clip(self.model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def risk(self, start: dict, interventions: dict | None = None) -> float:
        """'What-if' the naive way: edit the input columns, re-predict."""
        x = np.array([[start[k] * (1 + (interventions or {}).get(k, 0.0)) for k in OBS]])
        return float(self.model.predict_proba(x)[0, 1])
