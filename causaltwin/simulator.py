"""The hidden "real plant": a ground-truth structural causal model (SCM).

One step = one minute. Every causal effect acts with a lag of one step.
The simulator is vectorised over a fleet of N identical machines, so the
same code runs the single plant we observe *and* the fleet we experiment on.

Nothing outside this file (and the scorecard) is allowed to peek at the
true equations: discovery, experiments and the twin only see data.
"""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd

OBS = [
    "ambient_temp", "feed_rate", "coolant_flow", "spindle_load",
    "bearing_temp", "vibration", "acoustic_emission", "power_draw",
]
TARGETS = OBS + ["failure"]

# Ground truth (self-loops excluded: we score cross-variable edges only).
TRUE_EDGES_BEFORE = {
    ("feed_rate", "spindle_load"),
    ("spindle_load", "bearing_temp"),
    ("coolant_flow", "bearing_temp"),
    ("bearing_temp", "vibration"),
    ("spindle_load", "acoustic_emission"),
    ("spindle_load", "power_draw"),
    ("bearing_temp", "failure"),
}
REGIME_EDGE = ("ambient_temp", "bearing_temp")
TRUE_EDGES_AFTER = TRUE_EDGES_BEFORE | {REGIME_EDGE}

MAINTENANCE_T = 4000
REGIME_T = 7000
SHIFT_LEN = 480  # 8-hour shifts: logged, but they cause nothing


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Plant:
    """Vectorised ground-truth plant. state arrays all have shape (n,)."""

    def __init__(self, n: int = 1, seed: int = 0, regime_t: int = REGIME_T):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.regime_t = regime_t
        r = self.rng
        self.t = 0
        self.s = {
            # hidden / exogenous drivers
            "amb_ar": np.zeros(n),
            "feed_sp": np.full(n, 100.0),
            "feed_timer": r.integers(30, 120, n),
            "cool_off": np.zeros(n),
            "cool_timer": r.integers(60, 240, n),
            "clog": np.zeros(n),
            "H": np.clip(r.normal(1.0, 0.6, n), 0, 3),
            "batch_timer": r.integers(180, 300, n),
            # last observed values (equilibrium start)
            "ambient_temp": np.full(n, 22.0),
            "feed_rate": np.full(n, 100.0),
            "coolant_flow": np.full(n, 20.0),
            "spindle_load": np.full(n, 50.0),
            "bearing_temp": np.full(n, 55.0),
            "vibration": np.full(n, 2.0),
            "acoustic_emission": np.full(n, 46.0),
            "power_draw": np.full(n, 9.0),
        }

    # ------------------------------------------------------------------ state
    def snapshot(self) -> dict:
        return {"t": self.t, "regime_t": self.regime_t, "s": copy.deepcopy(self.s)}

    @classmethod
    def from_snapshot(cls, snap: dict, n: int, seed: int = 0, machine: int = 0) -> "Plant":
        """Clone machine `machine` of a snapshot into a fleet of n copies."""
        p = cls(n=1, seed=seed, regime_t=snap["regime_t"])
        p.n = n
        p.t = snap["t"]
        p.s = {k: np.repeat(np.asarray(v)[machine:machine + 1], n) for k, v in snap["s"].items()}
        return p

    # ------------------------------------------------------------------- step
    @staticmethod
    def _apply(x, spec):
        if spec is None:
            return x
        kind, val = spec
        if kind == "pct":
            return x * (1.0 + val)
        if kind == "add":
            return x + val
        if kind == "set":
            return np.broadcast_to(np.asarray(val, dtype=float), x.shape).copy()
        raise ValueError(kind)

    def step(self, interventions: dict | None = None) -> dict:
        """Advance one minute. interventions: {var: (kind, value)}, kind in pct|add|set."""
        iv = interventions or {}
        s, r, n, t = self.s, self.rng, self.n, self.t
        prev = {k: s[k].copy() for k in OBS}
        H_prev = s["H"].copy()

        # hidden / exogenous processes
        s["amb_ar"] = 0.97 * s["amb_ar"] + r.normal(0, 0.15, n)
        s["feed_timer"] -= 1
        m = s["feed_timer"] <= 0
        if m.any():
            s["feed_sp"][m] = np.clip(r.normal(100, 15, m.sum()), 65, 135)
            s["feed_timer"][m] = r.integers(30, 120, m.sum())
        s["cool_timer"] -= 1
        m = s["cool_timer"] <= 0
        if m.any():
            s["cool_off"][m] = r.normal(0, 1.5, m.sum())
            s["cool_timer"][m] = r.integers(60, 240, m.sum())
        s["clog"] = s["clog"] + 0.0011 + r.normal(0, 0.003, n)
        s["batch_timer"] -= 1
        m = s["batch_timer"] <= 0
        if m.any():
            s["H"][m] = np.clip(r.normal(1.0, 0.6, m.sum()), 0, 3)
            s["batch_timer"][m] = r.integers(180, 300, m.sum())

        regime = 1.0 if t >= self.regime_t else 0.0
        new = {}
        new["ambient_temp"] = 22 + 4 * np.sin(2 * np.pi * t / 1440) + s["amb_ar"]
        new["feed_rate"] = s["feed_sp"] + r.normal(0, 2.0, n)
        new["coolant_flow"] = 20 - s["clog"] + s["cool_off"] + r.normal(0, 0.4, n)
        new["spindle_load"] = 0.5 * prev["feed_rate"] + r.normal(0, 1.5, n)
        new["bearing_temp"] = (
            0.8 * prev["bearing_temp"]
            + 0.2 * (25 + 0.6 * prev["spindle_load"] - 1.5 * (prev["coolant_flow"] - 20)
                     + regime * 0.8 * (prev["ambient_temp"] - 22))
            + r.normal(0, 0.5, n)
        )
        new["vibration"] = 2 + 0.08 * (prev["bearing_temp"] - 55) + r.normal(0, 0.15, n)
        new["acoustic_emission"] = 40 + 6 * H_prev + 0.2 * (prev["spindle_load"] - 50) + r.normal(0, 1.5, n)
        new["power_draw"] = 5 + 0.08 * prev["spindle_load"] + r.normal(0, 0.2, n)
        for k in OBS:  # do-interventions act on the value the variable takes now
            new[k] = self._apply(new[k], iv.get(k))
        new["coolant_flow"] = np.maximum(new["coolant_flow"], 0.0)

        hazard = sigmoid(-9 + 0.35 * (prev["bearing_temp"] - 55) + 0.9 * H_prev)
        failure = (r.random(n) < hazard).astype(float)

        for k in OBS:
            s[k] = new[k]
        self.t += 1
        out = dict(new)
        out["failure"] = failure
        out["hazard"] = hazard
        return out


def run_plant(T: int = 12000, seed: int = 7):
    """Run the single observed plant. Returns (df, events, final_snapshot, hidden_df)."""
    p = Plant(n=1, seed=seed)
    rows, hidden, events = [], [], []
    for t in range(T):
        if t == MAINTENANCE_T:
            p.s["clog"][:] = 0.0
            events.append({"t": t, "type": "maintenance", "label": "Coolant line flushed (maintenance)"})
        if t == REGIME_T:
            events.append({"t": t, "type": "regime", "label": "Enclosure panel removed"})
        if t > 0 and t % SHIFT_LEN == 0:
            events.append({"t": t, "type": "shift", "label": "Shift change"})
        out = p.step()
        rows.append({k: float(out[k][0]) for k in TARGETS})
        hidden.append({"H": float(p.s["H"][0]), "clog": float(p.s["clog"][0]), "hazard": float(out["hazard"][0])})
        if out["failure"][0] > 0:
            events.append({"t": t, "type": "failure", "label": "Failure / fault trip"})
    df = pd.DataFrame(rows)
    df.index.name = "t"
    return df, events, p.snapshot(), pd.DataFrame(hidden)


def true_risk(snapshot: dict, interventions: dict | None = None, horizon: int = 60,
              n: int = 2000, seed: int = 123) -> float:
    """Ground-truth expected P(at least one failure in horizon) under a do-intervention."""
    p = Plant.from_snapshot(snapshot, n=n, seed=seed)
    surv = np.ones(n)
    for _ in range(horizon):
        out = p.step(interventions)
        surv *= 1 - out["hazard"]
    return float(1 - surv.mean())
