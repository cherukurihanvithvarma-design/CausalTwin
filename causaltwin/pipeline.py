"""Runs the whole CausalTwin chain once: plant -> discover -> experiment ->
twin -> recommend -> score. The dashboard caches the result."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .baseline import NaiveML
from .discovery import full_discovery
from .experiments import verify_edges
from .recommender import optimize_combo, pick_plan, recommend
from .robustness import load_saved
from .scorecard import decision_outcomes, heldout_metrics, ladder_scores, whatif_accuracy
from .simulator import OBS, run_plant
from .twin import Twin


def symptom_lever(df: pd.DataFrame) -> str:
    """What a human 'chases': the lever-sensor that looks most abnormal right now."""
    cand = ["vibration", "acoustic_emission"]
    z = {c: abs(df[c].iloc[-15:].mean() - df[c].mean()) / df[c].std() for c in cand}
    return max(z, key=z.get)


def run_all(seed: int = 7, target: float = 0.4, strict_target: float = 0.3) -> dict:
    t0 = time.time()
    df, events, snap, hidden = run_plant(seed=seed)
    edges, roll, changes, regime_start = full_discovery(df)
    edges = verify_edges(edges, snap, df.iloc[regime_start:])
    twin = Twin(edges, df.iloc[regime_start:])
    naive = NaiveML(df)
    start = df.iloc[-1].to_dict()

    fast = lambda iv: twin.risk(start, iv, twins=10, n_sims=20)["mean"]
    rec = recommend(fast, target=target)
    top = rec["top"]
    pct = top["needed_pct"] if not np.isnan(top["needed_pct"]) else top["best_pct"]
    causal_iv = {top["lever"]: pct}
    full = twin.risk(start, causal_iv)
    # the search used a fast twin; report headline numbers from the full one
    rec["base"] = twin.risk(start, {})["mean"]
    rec["top"]["risk_at_needed"] = full["mean"]

    # joint search over the two real levers (one grid, any target)
    combo = optimize_combo(fast, rec)
    strict = pick_plan(combo["grid"], combo["levers"], strict_target)
    strict_risk = twin.risk(start, strict["iv"])

    nrec = recommend(lambda iv: naive.risk(start, iv), target=target)
    ntop = nrec["top"]
    npct = ntop["needed_pct"] if not np.isnan(ntop["needed_pct"]) else ntop["best_pct"]
    naive_iv = {ntop["lever"]: npct}

    sym = symptom_lever(df)
    sym_iv = {sym: -0.5}
    strategies = {
        "CausalTwin": (causal_iv, full["mean"]),
        "Naive ML (best lever by its own what-if)": (naive_iv, naive.risk(start, naive_iv)),
        f"CausalTwin joint plan (stricter {strict_target * 100:.0f}% target)": (strict["iv"], strict_risk["mean"]),
        f"Chase the symptom (damp {sym})": (sym_iv, naive.risk(start, sym_iv)),
        "Do nothing": ({}, twin.risk(start, {})["mean"]),
    }
    return {
        "df": df, "events": events, "snapshot": snap, "hidden": hidden,
        "edges": edges, "roll": roll, "changes": changes, "regime_start": regime_start,
        "twin": twin, "naive": naive, "start": start,
        "rec": rec, "causal_iv": causal_iv, "causal_risk": full,
        "combo": combo, "strict_target": strict_target, "strict_plan": strict, "strict_risk": strict_risk,
        "heldout": heldout_metrics(df, snap), "robustness": load_saved(),
        "naive_rec": nrec, "naive_iv": naive_iv,
        "ladder": ladder_scores(edges),
        "whatif": whatif_accuracy(twin, naive, snap, start),
        "decisions": decision_outcomes(strategies, snap),
        "runtime_s": time.time() - t0,
    }
