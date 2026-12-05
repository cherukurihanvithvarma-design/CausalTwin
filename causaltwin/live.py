"""Live feed: keep the (simulated) machine running past minute 12 000.

Each tick advances the real plant a few minutes, appends the new sensor rows,
and asks the already-trained twin for the risk from the newest state. If the
operator applies a fix, the real plant gets that do()-intervention every
minute from then on, and the twin is told about it.

No re-discovery happens here: the causal graph and twin come from the
one-off analysis. Only the state moves.
"""
from __future__ import annotations

import pandas as pd

from .simulator import OBS, TARGETS, Plant
from .twin import MARKER_WIN


class LiveFeed:
    def __init__(self, snapshot: dict, history: pd.DataFrame, twin, seed: int = 2026,
                 keep: int = 600, twins: int = 10, n_sims: int = 20):
        self.plant = Plant.from_snapshot(snapshot, n=1, seed=seed)
        self.twin = twin
        self.keep = keep
        self.hist = history.tail(keep).copy()
        self.t0 = int(snapshot["t"])
        self.fix: dict = {}
        self.last_fix: dict = {}  # fix that was running when the newest row was measured
        self.fix_since: int | None = None
        self.failures: list[int] = []
        self.kw = dict(twins=twins, n_sims=n_sims)
        self.risk_log: list[dict] = []
        self.risk_log.append({"t": self.t, **self._risk()})

    @property
    def t(self) -> int:
        return int(self.plant.t)

    @property
    def last(self) -> dict:
        return self.hist.iloc[-1].to_dict()

    def advance(self, minutes: int = 5) -> list[int]:
        """Run the real plant forward. Returns minutes with a fault trip."""
        iv = {k: ("pct", v) for k, v in self.fix.items()}
        rows, trips = [], []
        for _ in range(minutes):
            t = self.t
            out = self.plant.step(iv)
            rows.append({"t": t, **{k: float(out[k][0]) for k in TARGETS}})
            if out["failure"][0] > 0:
                trips.append(t)
        new = pd.DataFrame(rows).set_index("t")
        self.hist = pd.concat([self.hist, new]).tail(self.keep)
        self.failures += trips
        self.last_fix = dict(self.fix)
        self.risk_log.append({"t": self.t, **self._risk()})
        return trips

    def _risk(self, fix: dict | None = None) -> dict:
        """Twin risk for the next hour from the newest state under `fix` (default: the running fix)."""
        fix = self.fix if fix is None else fix
        start = {k: float(v) for k, v in self.last.items()}
        for k, v in self.last_fix.items():  # undo the fix in the reading: the twin wants *natural* values
            start[k] = start[k] / (1 + v)
        recent = self.twin.recent_markers(self.hist[OBS].tail(MARKER_WIN + 1))
        r = self.twin.risk(start, fix, recent=recent, seed=1, **self.kw)
        return {"mean": r["mean"], "lo": r["lo"], "hi": r["hi"]}

    def what_if(self, fix: dict) -> dict:
        """Risk if `fix` were applied from now on (does not change the machine)."""
        return self._risk(fix)

    @property
    def risk(self) -> dict:
        return self.risk_log[-1]

    def apply_fix(self, fix: dict):
        self.risk_before_fix = self.risk["mean"]
        self.fix = dict(fix)
        self.fix_since = self.t
        self.risk_log[-1] = {"t": self.t, **self._risk()}

    def stop_fix(self):
        self.fix, self.fix_since = {}, None
        self.risk_log[-1] = {"t": self.t, **self._risk()}
