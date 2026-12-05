"""Rung 3 of the ladder: randomized experiments on the plant fleet.

For every discovered edge whose source we can physically wiggle, we add a
tiny random +/- delta "dither" to that source on ~200 sister machines,
every minute, for ~300 minutes. Because the dither is a coin flip, it
cannot be correlated with any hidden cause. So regressing target_{t+1} on
dither_t gives the *causal* effect, free of confounding.

An edge that discovery found but the experiment cannot reproduce was a
confounded edge (e.g. acoustic_emission -> failure, driven by hidden
material hardness). It gets labelled "refuted".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .simulator import OBS, Plant

# Sources we can dither during a test (a brake on the spindle, a jacket
# heater on the bearing, an active damper, ...). Ambient weather is not.
EXPERIMENTABLE = [v for v in OBS if v != "ambient_temp"]


def _effect(d, y, y_prev):
    """Regress y_{t+1} on dither d_t, with y_t as a precision covariate."""
    A = np.column_stack([np.ones_like(d), d, y_prev])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = len(y) - A.shape[1]
    cov = (resid @ resid / dof) * np.linalg.pinv(A.T @ A)
    se = np.sqrt(cov[1, 1])
    t = beta[1] / se
    return beta[1], se, 2 * stats.t.sf(abs(t), dof)


def dither_experiment(snapshot, source, delta, targets, n=200, steps=300, seed=0):
    """Run one randomized dither experiment. Returns {target: (effect_per_unit, se, p)}."""
    p = Plant.from_snapshot(snapshot, n=n, seed=seed)
    rng = np.random.default_rng(seed + 999)
    ds, ys, yprev = [], {k: [] for k in targets}, {k: [] for k in targets}
    prev_out = None
    d_prev = None
    for _ in range(steps):
        d = rng.choice([-delta, delta], n)
        out = p.step({source: ("add", d)})
        if d_prev is not None:
            ds.append(d_prev)
            for k in targets:
                ys[k].append(out[k])
                yprev[k].append(prev_out[k])
        prev_out, d_prev = out, d
    D = np.concatenate(ds)
    res = {}
    for k in targets:
        b, se, pv = _effect(D / delta, np.concatenate(ys[k]), np.concatenate(yprev[k]))
        res[k] = (b / delta, se / delta, pv)  # back to "per raw unit of source"
    return res


def verify_edges(edges: pd.DataFrame, snapshot, data: pd.DataFrame, n=200, steps=300,
                 seed=0, alpha=0.01) -> pd.DataFrame:
    """Add rung-3 columns to the discovered edges: status, exp_effect, exp_p."""
    e = edges.copy()
    e["status"] = "absent"
    e.loc[e.rung1, "status"] = "correlation only"
    e.loc[e.rung2, "status"] = "observational"
    e["exp_effect"], e["exp_se"], e["exp_p"] = np.nan, np.nan, np.nan
    cand = e[e.rung2 & ~e.self]
    for k, (src, grp) in enumerate(cand.groupby("source")):
        if src not in EXPERIMENTABLE:
            continue
        delta = float(data[src].std())
        targets = list(grp.target)
        res = dither_experiment(snapshot, src, delta, targets, n=n, steps=steps, seed=seed + 17 * k)
        for idx, row in grp.iterrows():
            b, se, pv = res[row.target]
            e.loc[idx, ["exp_effect", "exp_se", "exp_p"]] = b, se, pv
            same_sign = np.sign(b) == np.sign(row.coef)
            e.loc[idx, "status"] = "verified" if (pv < alpha and same_sign) else "refuted"
    return e
