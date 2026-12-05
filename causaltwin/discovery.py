"""Causal discovery from observational data (Ladder rungs 1 and 2).

Rung 1 (correlation):   corr(X_{t-1}, Y_t) is significant.
Rung 2 (conditioning):  X_{t-1} still predicts Y_t after conditioning on
                        every other observed variable at t-1.

Because time only flows forward, a lag-1 regression of Y_t on all
observed variables at t-1 is a conditional-independence test with the
direction already fixed. A symptom (vibration) loses its edge to failure
once its cause (bearing_temp) is in the conditioning set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .simulator import OBS, TARGETS

SOURCES = OBS  # failure is a terminal event, never a cause


def _ols(X, y):
    """OLS with intercept. Returns coefs (no intercept), t-stats, dof, residual std."""
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = n - k - 1
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    return beta, beta / se, dof, np.sqrt(sigma2)


def logit_fit(X, y, iters=30, ridge=1e-6):
    """Logistic regression by Newton-Raphson with manual Hessian -> Wald SEs."""
    n, k = X.shape
    A = np.column_stack([np.ones(n), X])
    beta = np.zeros(k + 1)
    beta[0] = np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
    for _ in range(iters):
        eta = np.clip(A @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        g = A.T @ (y - p) - ridge * beta
        W = p * (1 - p)
        Hs = (A * W[:, None]).T @ A + ridge * np.eye(k + 1)
        step = np.linalg.solve(Hs, g)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.pinv(Hs)))
    return beta, beta / se


N_EXTRA_LAGS = 2  # own lags 2..3 of the target, to soak up hidden slow drifts


def lagged(df: pd.DataFrame):
    """X: sources at t-1. Y: targets at t. Z: each source at t-2, t-3 (used as
    extra controls for its own target only)."""
    v = df[SOURCES].values
    k = N_EXTRA_LAGS + 1
    X = v[k - 1:-1]
    Y = df[TARGETS].values[k:]
    Z = np.stack([v[k - 1 - L:len(v) - 1 - L] for L in range(1, k)], axis=2)
    return X, Y, Z


def discover_arrays(X, Y, Z, alpha: float = 0.001, min_r: float = 0.08,
                    alpha_fail: float = 0.01) -> pd.DataFrame:
    """Lagged discovery on pre-lagged arrays (see lagged())."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xs = (X - mu) / sd
    n = len(X)
    rows = []
    for j, tgt in enumerate(TARGETS):
        y = Y[:, j]
        A = Xs
        if tgt in SOURCES:  # add the target's own deeper lags as controls
            zi = Z[:, SOURCES.index(tgt), :]
            A = np.column_stack([Xs, (zi - zi.mean(0)) / (zi.std(0) + 1e-12)])
        dof = n - A.shape[1] - 1
        if tgt == "failure":
            beta, tstat = logit_fit(A, y)
        else:
            beta, tstat, _, _ = _ols(A, y)
        for i, src in enumerate(SOURCES):
            tt = tstat[i + 1]
            pr = tt / np.sqrt(tt ** 2 + dof)  # partial correlation from the t-stat
            z = np.arctanh(np.clip(pr, -0.999999, 0.999999)) * np.sqrt(max(n - len(SOURCES) - 3, 1))
            p_partial = 2 * stats.norm.sf(abs(z))  # Fisher-z
            mr = np.corrcoef(X[:, i], y)[0, 1] if y.std() > 0 else 0.0
            zm = np.arctanh(np.clip(mr, -0.999999, 0.999999)) * np.sqrt(n - 3)
            p_marg = 2 * stats.norm.sf(abs(zm))
            rows.append({
                "source": src, "target": tgt,
                "coef_std": beta[i + 1],      # per 1 sd of source (log-odds for failure)
                "coef": beta[i + 1] / sd[i],  # per raw unit of source
                "partial_r": pr, "p_partial": p_partial,
                "marginal_r": mr, "p_marginal": p_marg,
                # failure is rare + binary: r is a poor scale, so gate on p only
                "rung1": bool(p_marg < alpha_fail) if tgt == "failure" else bool(p_marg < alpha and abs(mr) > min_r),
                "rung2": bool(p_partial < alpha_fail) if tgt == "failure" else bool(p_partial < alpha and abs(pr) > min_r),
            })
    out = pd.DataFrame(rows)
    out["self"] = out.source == out.target
    return out


def discover(df: pd.DataFrame, **kw) -> pd.DataFrame:
    """One pass of lagged discovery on a contiguous stretch of data."""
    return discover_arrays(*lagged(df), **kw)


def block_bootstrap(df: pd.DataFrame, n_boot: int = 30, block: int = 200, seed: int = 0, **kw) -> pd.Series:
    """Fraction of block-bootstrap resamples in which each edge survives Rung 2.
    Lag pairs are formed inside each block, so no lag crosses a block seam."""
    rng = np.random.default_rng(seed)
    n = len(df)
    nb = int(np.ceil(n / block))
    vals = df[SOURCES + ["failure"]]
    counts = None
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, nb)
        Xs, Ys, Zs = zip(*(lagged(vals.iloc[s:s + block]) for s in starts))
        res = discover_arrays(np.vstack(Xs), np.vstack(Ys), np.concatenate(Zs), **kw)
        c = res.set_index(["source", "target"]).rung2.astype(int)
        counts = c if counts is None else counts + c
    return counts / n_boot


def rolling(df: pd.DataFrame, window: int = 3000, step: int = 1000, **kw) -> pd.DataFrame:
    """Partial correlation of every edge in sliding windows -> dynamic graph."""
    out = []
    for start in range(0, len(df) - window + 1, step):
        res = discover(df.iloc[start:start + window], **kw)
        res["win_start"], res["win_end"] = start, start + window
        out.append(res)
    return pd.concat(out, ignore_index=True)


def detect_changes(roll: pd.DataFrame, df: pd.DataFrame, min_jump: float = 0.15) -> list[dict]:
    """Edges that switch on/off between windows, with a change-point scan for each."""
    roll = roll[~roll.self]
    wins = sorted(roll.win_start.unique())
    changes = []
    for (src, tgt), g in roll.groupby(["source", "target"]):
        g = g.sort_values("win_start")
        on, r = g.rung2.values, g.partial_r.abs().values
        # a regime change = consistently off, then consistently on (or vice
        # versa), AND a clear jump in strength -- not an edge flickering at
        # the significance threshold.
        for k in range(1, len(on)):
            strong = max(r[k:].mean(), r[:k].mean()) >= min_jump and min(r[k:].mean(), r[:k].mean()) < 0.05
            if strong and on[k] != on[k - 1] and all(on[k:] == on[k]) and all(on[:k] == on[k - 1]):
                tau = changepoint(df, src, tgt, lo=wins[k - 1], hi=wins[k] + 3000)
                changes.append({"source": src, "target": tgt, "appeared": bool(on[k]),
                                "window": int(wins[k]), "t_change": tau})
    return changes


def changepoint(df: pd.DataFrame, src: str, tgt: str, lo: int, hi: int, grid: int = 50) -> int:
    """Pick tau minimising RSS of Y_t ~ others + src*1[t<tau] + src*1[t>=tau]."""
    X, Y, _ = lagged(df)
    y = Y[:, TARGETS.index(tgt)]
    i = SOURCES.index(src)
    others = np.delete(X, i, axis=1)
    x = X[:, i] - X[:, i].mean()
    t = np.arange(len(df) - len(y), len(df))
    best, best_tau = np.inf, lo
    for tau in range(max(lo, 200), min(hi, len(df) - 200), grid):
        post = (t >= tau).astype(float)
        A = np.column_stack([np.ones(len(y)), others, x * (1 - post), x * post])
        _, rss, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = rss[0] if len(rss) else np.inf
        if r < best:
            best, best_tau = r, tau
    return int(best_tau)


def full_discovery(df: pd.DataFrame, n_boot: int = 30, seed: int = 0, **kw):
    """Global pass + bootstrap + rolling windows + regime detection.
    Returns (edges_df on the current regime, roll_df, changes, regime_start)."""
    roll = rolling(df, **kw)
    changes = detect_changes(roll, df)
    regime_start = max([c["t_change"] for c in changes], default=0)
    cur = df.iloc[regime_start:]
    edges = discover(cur, **kw)
    conf = block_bootstrap(cur, n_boot=n_boot, seed=seed, **kw)
    edges["confidence"] = [conf.get((s, t), 0.0) for s, t in zip(edges.source, edges.target)]
    edges["new_edge"] = [any(c["source"] == s and c["target"] == t and c["appeared"] for c in changes)
                         for s, t in zip(edges.source, edges.target)]
    return edges, roll, changes, regime_start
