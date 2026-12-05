"""End-to-end checks that the demo story holds.
Run: python -m tests.test_pipeline   (or python -m pytest -q if pytest is installed)"""
try:
    import pytest
except ImportError:  # pytest optional
    pytest = None

from causaltwin.pipeline import run_all
from causaltwin.simulator import REGIME_T


@(pytest.fixture(scope="module") if pytest else (lambda f: f))
def R():
    return run_all(seed=7)


def edge(R, s, t):
    e = R["edges"]
    return e[(e.source == s) & (e.target == t)].iloc[0]


def test_regime_change_detected_near_panel_removal(R):
    ch = [c for c in R["changes"] if (c["source"], c["target"]) == ("ambient_temp", "bearing_temp")]
    assert ch and abs(ch[0]["t_change"] - REGIME_T) <= 200


def test_trap1_vibration_is_correlated_but_conditioned_away(R):
    row = edge(R, "vibration", "failure")
    assert row.rung1 and not row.rung2


def test_trap2_acoustic_survives_conditioning_but_experiment_refutes(R):
    row = edge(R, "acoustic_emission", "failure")
    assert row.rung2 and row.status == "refuted"


def test_root_cause_verified(R):
    assert edge(R, "coolant_flow", "bearing_temp").status == "verified"
    assert edge(R, "bearing_temp", "failure").status == "verified"


def test_final_graph_matches_truth(R):
    final = R["ladder"].iloc[-1]
    assert final.precision == 1.0 and final.recall == 1.0


def test_recommendation_is_coolant_and_works_in_real_plant(R):
    assert R["rec"]["top"]["lever"] == "coolant_flow"
    d = R["decisions"].set_index("strategy")
    assert d.loc["CausalTwin", "real_reduction"] > 0.3
    sym = [s for s in d.index if s.startswith("Chase the symptom")][0]
    assert abs(d.loc[sym, "real_reduction"]) < 0.02


def test_twin_predicts_effects_better_than_naive(R):
    w = R["whatif"]
    twin_err = (w.twin_effect - w.truth_effect).abs().mean()
    naive_err = (w.naive_effect - w.truth_effect).abs().mean()
    assert twin_err < naive_err / 3


def test_joint_plan_reaches_target_no_single_lever_can(R):
    t = R["rec"]["table"].set_index("lever")
    assert t.loc["coolant_flow", "best_risk"] > R["strict_target"]  # coolant alone can't
    plan = R["strict_plan"]
    assert plan["meets_target"] and not plan["single_lever"]
    d = R["decisions"].set_index("strategy")
    joint = [s for s in d.index if s.startswith("CausalTwin joint plan")][0]
    assert d.loc[joint, "real_reduction"] > d.loc["CausalTwin", "real_reduction"]


def test_joint_search_never_costlier_than_single_lever(R):
    from causaltwin.recommender import LEVERS, pick_plan
    c, top = R["combo"], R["rec"]["top"]
    plan = pick_plan(c["grid"], c["levers"], R["rec"]["target"])
    assert plan["cost"] <= LEVERS[top["lever"]]["cost"] * abs(top["needed_pct"]) + 1e-9


def test_heldout_is_a_clean_time_split_and_twin_predicts_well(R):
    h = R["heldout"]
    assert h["test_from"] > h["train_rows"]
    auc = h["table"].set_index("model")["ROC-AUC"]
    assert auc["CausalTwin"] > 0.75 and auc["CausalTwin"] >= auc.iloc[1] - 0.05


def test_graph_holds_on_plants_never_seen():
    from causaltwin.robustness import score_seed
    for seed in (1, 123):
        r = score_seed(seed)
        assert r["recall"] == 1.0 and r["precision"] >= 0.8 and r["regime_error"] == 0


def test_live_feed_fix_cools_bearing_and_cuts_risk(R):
    from causaltwin.live import LiveFeed
    L = LiveFeed(R["snapshot"], R["df"], R["twin"])
    for _ in range(4):
        L.advance(5)
    before, bt_before = L.risk["mean"], L.last["bearing_temp"]
    L.apply_fix(R["causal_iv"])
    assert abs(L.risk["mean"] - L.what_if(R["causal_iv"])["mean"]) < 1e-9  # no double-counting the fix
    for _ in range(8):
        L.advance(5)
    assert L.t == L.t0 + 60
    assert L.risk["mean"] < before - 0.3 and L.last["bearing_temp"] < bt_before - 5


if __name__ == "__main__":  # works without pytest: python -m tests.test_pipeline
    import sys
    data = run_all(seed=7)
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(data) if fn.__code__.co_argcount else fn()
                print("PASS", name)
            except AssertionError:
                fails += 1
                print("FAIL", name)
    sys.exit(fails)
