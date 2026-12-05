"""Is the graph score real, or tuned to one plant?

The discovery thresholds were chosen while looking at seed 7. The honest
test is to run the exact same code, unchanged, on plants it has never seen
(other random seeds) and report the spread.

Takes ~10 s per seed, so the dashboard reads a saved CSV.
Regenerate:  python -m causaltwin.robustness
"""
from __future__ import annotations

import os
import warnings

import pandas as pd

from .discovery import full_discovery
from .experiments import verify_edges
from .scorecard import ladder_scores
from .simulator import REGIME_T, TRUE_EDGES_AFTER, run_plant

UNSEEN_SEEDS = [1, 2, 3, 11, 23, 42, 99, 123]
CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "robustness.csv")


def score_seed(seed: int) -> dict:
    df, _, snap, _ = run_plant(seed=seed)
    edges, _, _, rs = full_discovery(df)
    edges = verify_edges(edges, snap, df.iloc[rs:])
    lad = ladder_scores(edges).set_index("graph")
    r2, r3 = lad.iloc[1], lad.iloc[2]
    e = edges[~edges.self & edges.status.isin(["verified", "observational"])]
    fake = [f"{a}→{b}" for a, b in zip(e.source, e.target) if (a, b) not in TRUE_EDGES_AFTER]
    return {"seed": seed, "regime_found_at": rs, "regime_error": abs(rs - REGIME_T),
            "rung2_precision": r2.precision, "precision": r3.precision, "recall": r3.recall,
            "f1": r3.f1, "SHD": int(r3.SHD), "fake_edges": ", ".join(fake) or "—"}


def seed_sweep(seeds=UNSEEN_SEEDS) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    return pd.DataFrame([score_seed(s) for s in seeds])


def load_saved() -> pd.DataFrame | None:
    return pd.read_csv(CSV) if os.path.exists(CSV) else None


if __name__ == "__main__":
    out = seed_sweep()
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    out.to_csv(CSV, index=False)
    print(out.to_string(index=False))
    print(f"\nmean precision {out.precision.mean():.3f}  recall {out.recall.mean():.3f}  "
          f"F1 {out.f1.mean():.3f}  -> saved {CSV}")
