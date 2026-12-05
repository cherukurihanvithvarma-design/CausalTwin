"""Validation scorecard: we built the plant, so we can grade ourselves.

1. Graph recovery: do the edges we found match the true wiring?
   (precision, recall, structural Hamming distance) -- per rung of the ladder.
2. What-if accuracy: twin vs naive ML vs the real plant under interventions.
3. Decision quality: apply each method's recommended action to the real
   plant and see what actually happens.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulator import TRUE_EDGES_AFTER, true_risk


def graph_metrics(pred: set, truth: set = TRUE_EDGES_AFTER) -> dict:
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    prec = tp / (tp + fp) if pred else 0.0
    rec = tp / (tp + fn) if truth else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"edges": len(pred), "true_pos": tp, "false_pos": fp, "missed": fn,
            "precision": prec, "recall": rec, "f1": f1, "SHD": fp + fn}


def ladder_scores(edges: pd.DataFrame) -> pd.DataFrame:
    e = edges[~edges.self]
    graphs = {
        "Rung 1 · correlation": set(zip(e[e.rung1].source, e[e.rung1].target)),
        "Rung 2 · survives conditioning": set(zip(e[e.rung2].source, e[e.rung2].target)),
        "Rung 3 · after experiments": set(zip(*e[e.status.isin(["verified", "observational"])][["source", "target"]].values.T))
        if e.status.isin(["verified", "observational"]).any() else set(),
    }
    return pd.DataFrame([{"graph": k, **graph_metrics(v)} for k, v in graphs.items()])


WHATIF_GRID = [
    {}, {"coolant_flow": 0.25}, {"coolant_flow": 0.5}, {"coolant_flow": 0.75}, {"coolant_flow": 1.0},
    {"feed_rate": -0.15}, {"feed_rate": -0.3}, {"vibration": -0.5}, {"acoustic_emission": -0.5},
    {"coolant_flow": 0.5, "feed_rate": -0.2},
]


def label(iv: dict) -> str:
    if not iv:
        return "do nothing"
    return " + ".join(f"{k} {v * 100:+.0f}%" for k, v in iv.items())


def whatif_accuracy(twin, naive, snapshot, start, grid=WHATIF_GRID) -> pd.DataFrame:
    rows = []
    for iv in grid:
        r = twin.risk(start, iv)
        rows.append({
            "intervention": label(iv),
            "twin": r["mean"], "twin_lo": r["lo"], "twin_hi": r["hi"],
            "naive_ml": naive.risk(start, iv),
            "truth": true_risk(snapshot, {k: ("pct", v) for k, v in iv.items()}),
        })
    df = pd.DataFrame(rows)
    df["twin_err"] = (df.twin - df.truth).abs()
    df["naive_err"] = (df.naive_ml - df.truth).abs()
    # how well does each method predict the *change* caused by the action?
    base = df.iloc[0]
    df["truth_effect"] = df.truth - base.truth
    df["twin_effect"] = df.twin - base.twin
    df["naive_effect"] = df.naive_ml - base.naive_ml
    return df


def decision_outcomes(strategies: dict, snapshot) -> pd.DataFrame:
    """strategies: {name: (intervention_dict, predicted_risk)} -> real outcome."""
    base = true_risk(snapshot, {})
    rows = []
    for name, (iv, pred) in strategies.items():
        real = true_risk(snapshot, {k: ("pct", v) for k, v in iv.items()})
        rows.append({"strategy": name, "action": label(iv), "predicted_risk": pred,
                     "real_risk": real, "real_reduction": base - real})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ held-out test
def _cls_metrics(y, p, thr=0.5) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                                 confusion_matrix, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "accuracy": accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "F1": f1_score(y, yhat, zero_division=0),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def heldout_metrics(df: pd.DataFrame, snapshot, test_minutes: int = 1000, every: int = 5,
                    horizon: int = 60, n_sims: int = 20) -> dict:
    """Train on the past, test on the future -- no peeking.

    Everything (regime detection, graph discovery, experiments, twin fit,
    naive ML fit) is redone on the timeline *before* the last `test_minutes`.
    (Not a fixed 80%: after the t=7000 regime change the twin needs enough
    failures to re-learn the failure edge -- with 2600 minutes it can't.) Both
    models then predict 'failure within 60 min' on the unseen last part.
    A random split would leak: neighbouring minutes are near-copies.
    """
    from .baseline import NaiveML, future_failure
    from .discovery import full_discovery
    from .experiments import verify_edges
    from .twin import MARKER_WIN, Twin

    cut = len(df) - test_minutes
    train = df.iloc[:cut]
    edges, _, _, rs = full_discovery(train)
    edges = verify_edges(edges, snapshot, train.iloc[rs:])
    twin = Twin(edges, train.iloc[rs:], n_twins=1)
    naive = NaiveML(train, horizon=horizon)

    y_all = future_failure(df["failure"].values, horizon)
    rows = np.arange(cut + MARKER_WIN + 1, len(df) - horizon, every)
    y = y_all[rows]
    p_twin, p_naive = [], []
    for t in rows:
        start = df.iloc[t].to_dict()
        recent = twin.recent_markers(df.iloc[t - MARKER_WIN - 1:t + 1])
        r, _ = twin.simulate(start, {}, horizon=horizon, n_sims=n_sims, recent=recent, seed=int(t))
        p_twin.append(r.mean())
        p_naive.append(naive.risk(start))
    p_twin, p_naive = np.array(p_twin), np.array(p_naive)
    failure_parents = sorted(twin.parents["failure"])
    table = pd.DataFrame([{"model": "CausalTwin", **_cls_metrics(y, p_twin)},
                          {"model": "Naive ML (gradient boosting)", **_cls_metrics(y, p_naive)}])
    return {"table": table, "train_rows": cut, "test_rows": len(rows), "test_from": int(rows[0]),
            "base_rate": float(y.mean()), "failure_parents": failure_parents, "y": y, "p_twin": p_twin, "p_naive": p_naive}
