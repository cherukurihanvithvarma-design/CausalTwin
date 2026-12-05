"""The causal digital twin: a learned SCM we can run "what if" on.

Each variable gets a small model built ONLY from its trusted causal
parents (verified by experiment, or observational when we cannot
experiment). Failure gets a logistic model.

Refuted edges are never levers. But a refuted source can still carry
information about a hidden cause (acoustic emission "hears" material
hardness). So the failure model may keep it as a *marker*: it reads the
marker's natural value, which an intervention on the marker cannot move.

To be honest about uncertainty we fit 20 twins on block-bootstrap
resamples, and run each 30 times with fresh noise. The spread across
twins becomes the 90% interval on the predicted risk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .discovery import SOURCES, logit_fit
from .simulator import OBS

TRUSTED = ("verified", "observational")
MARKER_WIN = 15  # minutes


def parent_sets(edges: pd.DataFrame) -> dict:
    """{node: [parents]} from the verified/observational edges (+ own lag if found)."""
    ps = {}
    for node in OBS + ["failure"]:
        g = edges[(edges.target == node) & edges.rung2]
        cross = list(g[~g.self & g.status.isin(TRUSTED)].source)
        own = [node] if (node in OBS and g.self.any()) else []
        ps[node] = own + cross
    return ps


def marker_sets(edges: pd.DataFrame) -> dict:
    """{node: [refuted sources kept only as hidden-state markers]} (failure only)."""
    g = edges[(edges.target == "failure") & edges.rung2 & (edges.status == "refuted")]
    return {"failure": list(g.source)}


class Twin:
    def __init__(self, edges: pd.DataFrame, data: pd.DataFrame, n_twins: int = 20,
                 block: int = 200, seed: int = 0):
        self.parents = parent_sets(edges)
        self.markers = marker_sets(edges)
        self.data = data
        self._mbeta = {}
        rng = np.random.default_rng(seed)
        prev = data[SOURCES].values[:-1]
        # A marker's useful signal is the part its known causes don't explain
        # (AE minus the spindle-load effect = the "hardness" signal). It is
        # read as a 15-min rolling mean, both when fitting and when simulating.
        self.marker_signal = self._marker_signal(data)
        prev_smooth = self.marker_signal.rolling(MARKER_WIN, min_periods=1).mean().values[:-1]
        nxt = data[OBS + ["failure"]].values[1:]
        n = len(prev)
        self.fits = []
        for b in range(n_twins):
            if b == 0:
                idx = np.arange(n)  # twin 0 = fit on all data
            else:
                starts = rng.integers(0, n - block, int(np.ceil(n / block)))
                idx = np.concatenate([np.arange(s, s + block) for s in starts])
            self.fits.append(self._fit(prev[idx], nxt[idx], prev_smooth[idx]))

    def _marker_signal(self, data: pd.DataFrame, refit: bool = True) -> pd.DataFrame:
        """refit=False reuses the training-time coefficients (no test leakage)."""
        sig = data[SOURCES].copy()
        for m in self.markers.get("failure", []):
            cross = [p for p in self.parents[m] if p != m]
            y = data[m].values[1:]
            X = data[cross].values[:-1]
            A = np.column_stack([np.ones(len(y)), X])
            if refit or m not in self._mbeta:
                self._mbeta[m], *_ = np.linalg.lstsq(A, y, rcond=None)
            beta = self._mbeta[m]
            resid = np.r_[0.0, y - A @ beta]
            sig[m] = resid
        return sig

    def _fit(self, P, Y, Ps):
        fit = {}
        for j, node in enumerate(OBS + ["failure"]):
            names = self.parents[node] + self.markers.get(node, [])
            cols = [SOURCES.index(p) for p in names]
            X = P[:, cols]
            y = Y[:, j]
            if node == "failure":
                nat = [SOURCES.index(m) for m in self.markers.get(node, [])]
                X = np.column_stack([P[:, cols[:len(cols) - len(nat)]], Ps[:, nat]])
                beta, _ = logit_fit(X, y)
                fit[node] = (cols, beta, nat)
            else:
                A = np.column_stack([np.ones(len(y)), X])
                beta, *_ = np.linalg.lstsq(A, y, rcond=None)
                sd = float(np.std(y - A @ beta))
                fit[node] = (cols, beta, sd)
        return fit

    # ------------------------------------------------------------ what-if
    def simulate(self, start: dict, interventions: dict | None = None, horizon: int = 60,
                 n_sims: int = 30, seed: int = 1, twins: int | None = None,
                 recent: np.ndarray | None = None):
        """interventions: {var: pct_change}. Returns per-twin risk (array) and
        the mean trajectory of every variable (DataFrame, horizon rows)."""
        iv = interventions or {}
        rng = np.random.default_rng(seed)
        fits = self.fits[:twins] if twins else self.fits
        risks, trajs = [], []
        x0 = np.array([start[k] for k in SOURCES], dtype=float)
        # The hidden state a marker "hears" (e.g. batch hardness) is slow, so
        # over the horizon we hold each marker at its recent natural average.
        if recent is None:
            recent = self.marker_signal.tail(MARKER_WIN).mean().values
        for fit in fits:
            X = np.tile(x0, (n_sims, 1))  # actual values (after interventions)
            Xn = X.copy()                 # natural values: what each var would be
            surv = np.ones(n_sims)        # without an intervention on itself
            traj = []
            for _ in range(horizon):
                cols, beta, nat = fit["failure"]
                inp = X.copy()
                inp[:, nat] = recent[nat]  # markers: natural, recent, held fixed
                eta = beta[0] + inp[:, cols] @ beta[1:]
                h = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
                surv *= 1 - h
                new, newn = np.empty_like(X), np.empty_like(X)
                for j, node in enumerate(OBS):
                    cols, beta, sd = fit[node]
                    inp = X.copy()
                    inp[:, j] = Xn[:, j]  # own-lag dynamics run on the natural value
                    newn[:, j] = beta[0] + inp[:, cols] @ beta[1:] + rng.normal(0, sd, n_sims)
                    new[:, j] = newn[:, j] * (1 + iv.get(node, 0.0))
                X, Xn = new, newn
                traj.append(np.append(X.mean(0), h.mean()))
            risks.append(1 - surv.mean())
            trajs.append(traj)
        traj = pd.DataFrame(np.mean(trajs, axis=0), columns=SOURCES + ["hazard"])
        return np.array(risks), traj

    def recent_markers(self, window: pd.DataFrame) -> np.ndarray:
        """Marker state as seen at the last row of `window` (>= MARKER_WIN+1 rows)."""
        return self._marker_signal(window, refit=False).tail(MARKER_WIN).mean().values

    def risk(self, start: dict, interventions: dict | None = None, **kw) -> dict:
        r, traj = self.simulate(start, interventions, **kw)
        return {"mean": float(r.mean()), "lo": float(np.percentile(r, 5)),
                "hi": float(np.percentile(r, 95)), "traj": traj}
