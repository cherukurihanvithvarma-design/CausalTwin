"""Find the smallest change that brings failure risk under a target.

For each lever (something an operator can actually turn) we sweep a grid
of % changes through the twin, and report:
  * the smallest change that gets risk under the target, and
  * the best risk the lever can ever reach inside its safe bounds.
A lever whose best case barely moves the risk (vibration damping) is
called out as "negligible" -- that is the correlation trap, defused.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVERS = {
    "coolant_flow":      {"label": "coolant flow",        "lo": 0.0,  "hi": 1.0, "cost": 1.0},
    "feed_rate":         {"label": "feed rate",           "lo": -0.3, "hi": 0.0, "cost": 2.0},  # slows output
    "vibration":         {"label": "vibration (damping)", "lo": -0.5, "hi": 0.0, "cost": 1.5},
    "acoustic_emission": {"label": "acoustic damping",    "lo": -0.5, "hi": 0.0, "cost": 1.5},
}


def _grid(lo, hi, step):
    pos = np.arange(step, hi + 1e-9, step) if hi > 0 else np.array([])
    neg = -np.arange(step, -lo + 1e-9, step) if lo < 0 else np.array([])
    return pos, neg


def sweep(risk_fn, var, step=0.05):
    """risk_fn({var: pct}) -> float. Returns DataFrame pct, risk for the lever."""
    spec = LEVERS[var]
    pos, neg = _grid(spec["lo"], spec["hi"], step)
    rows = [{"pct": 0.0, "risk": risk_fn({})}]
    for pct in np.r_[pos, neg]:
        rows.append({"pct": float(pct), "risk": risk_fn({var: float(pct)})})
    return pd.DataFrame(rows).sort_values("pct").reset_index(drop=True)


def recommend(risk_fn, target=0.4, step=0.05) -> dict:
    """Rank levers. risk_fn maps {var: pct} -> predicted 60-min risk."""
    base = risk_fn({})
    table, sweeps = [], {}
    for var, spec in LEVERS.items():
        sw = sweep(risk_fn, var, step)
        sweeps[var] = sw
        best = sw.loc[sw.risk.idxmin()]
        ok = sw[(sw.risk <= target) & (sw.pct != 0)].copy()
        if len(ok):
            ok["size"] = ok.pct.abs()
            first = ok.sort_values("size").iloc[0]
            needed, at = float(first.pct), float(first.risk)
        else:
            needed, at = np.nan, np.nan
        table.append({
            "lever": var, "label": spec["label"], "cost": spec["cost"],
            "best_pct": float(best.pct), "best_risk": float(best.risk),
            "max_reduction": float(base - best.risk),
            "needed_pct": needed, "risk_at_needed": at,
            "score": spec["cost"] * abs(needed) if not np.isnan(needed) else np.inf,
        })
    tab = pd.DataFrame(table).sort_values(["score", "best_risk"]).reset_index(drop=True)
    top = tab.iloc[0]
    return {"base": base, "table": tab, "sweeps": sweeps, "top": top.to_dict(), "target": target}


def _axis(var, step):
    spec = LEVERS[var]
    pos, neg = _grid(spec["lo"], spec["hi"], step)
    return np.r_[0.0, pos, neg]


def optimize_combo(risk_fn, rec: dict, step: float = 0.05, negligible: float = 0.01) -> dict:
    """Joint search over the two strongest *real* levers.

    Levers whose best case moves risk < `negligible` (symptoms, refuted
    markers) are dropped first. Then every pair of settings on a grid is run
    through the twin once. `pick_plan` then chooses the cheapest plan for any
    target (cost = sum of cost x |% change|). Single-lever plans sit on the
    grid's axes, so a combined plan is never worse than the best single lever.
    """
    tab = rec["table"]
    real = tab[tab.max_reduction >= negligible].sort_values("max_reduction", ascending=False)
    levers = list(real.lever[:2])
    if len(levers) < 2:
        return {"levers": levers, "grid": pd.DataFrame(), "best": None, "frontier": pd.DataFrame()}
    a, b = levers
    rows = []
    for pa in _axis(a, step):
        for pb in _axis(b, step):
            iv = {k: float(v) for k, v in ((a, pa), (b, pb)) if v != 0}
            cost = LEVERS[a]["cost"] * abs(pa) + LEVERS[b]["cost"] * abs(pb)
            rows.append({a: float(pa), b: float(pb), "cost": cost, "risk": risk_fn(iv)})
    grid = pd.DataFrame(rows)
    # cheapest way to reach each risk level (the trade-off curve)
    g = grid.sort_values(["cost", "risk"])
    frontier = g[g.risk < g.risk.cummin().shift(fill_value=np.inf)]
    return {"levers": levers, "grid": grid, "frontier": frontier,
            "best": pick_plan(grid, levers, rec["target"])}


def pick_plan(grid: pd.DataFrame, levers: list, target: float) -> dict:
    """Cheapest grid plan with risk <= target (else the lowest-risk plan)."""
    ok = grid[grid.risk <= target].sort_values(["cost", "risk"])
    best = (ok if len(ok) else grid.sort_values("risk")).iloc[0].to_dict()
    best["meets_target"] = bool(len(ok))
    best["single_lever"] = sum(best[k] != 0 for k in levers) <= 1
    best["iv"] = {k: best[k] for k in levers if best[k] != 0}
    return best


def combo_sentence(combo: dict, base: float, risk: float, ci: tuple | None = None) -> str:
    best = combo["best"]
    if not best or not best["iv"]:
        return "No combined plan beats doing nothing."
    parts = [f"{'raise' if v > 0 else 'cut'} {LEVERS[k]['label']} {abs(v) * 100:.0f}%" for k, v in best["iv"].items()]
    s = " + ".join(parts).capitalize() + f" → failure risk {base * 100:.0f}% → {risk * 100:.0f}%"
    if ci:
        s += f" (90% CI {ci[0] * 100:.0f}–{ci[1] * 100:.0f}%)"
    return s + f" · cost {best['cost']:.2f}"


def sentence(rec: dict, ci: tuple | None = None, negligible: float = 0.01) -> str:
    top = rec["top"]
    pct = top["needed_pct"] if not np.isnan(top["needed_pct"]) else top["best_pct"]
    risk = top["risk_at_needed"] if not np.isnan(top["risk_at_needed"]) else top["best_risk"]
    verb = "Increase" if pct > 0 else "Reduce"
    s = f"{verb} {top['label']} by {abs(pct) * 100:.0f}% → failure risk {rec['base'] * 100:.0f}% → {risk * 100:.0f}%"
    if ci:
        s += f" (90% CI {ci[0] * 100:.0f}–{ci[1] * 100:.0f}%)"
    s += "."
    dead = rec["table"][rec["table"].max_reduction.abs() < negligible]
    if len(dead):
        s += " " + "; ".join(f"Changing {r.label}: <{negligible * 100:.0f}% effect" for r in dead.itertuples()) + "."
    return s
