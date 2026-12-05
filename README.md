# 🧭 CausalTwin

> **Predictive AI tells you *what* will break. CausalTwin tells you *what to change* — by how much — and proves it before you touch the machine.**

SNH Hackathon · AI track · Problem 01

## The story

It's 2 a.m. The alarm says **88% failure risk** in the next hour, and vibration is spiking.
The team replaces the bearing. The machine fails again.

Vibration was a *symptom*. The root cause was a clogging **coolant line**.

A correlation model can't tell those apart. CausalTwin climbs Pearl's **Ladder of Causation** to do it:

| Rung | Question | How CausalTwin answers it | Graph precision* |
|---|---|---|---|
| 1 · Association | Do X and Y move together? | lagged correlation | **14%** (58 edges, 50 fake) |
| 2 · Conditioning | Does X still predict Y once everything else is known? | lagged partial correlation + block bootstrap | **89%** (1 fake edge left) |
| 3 · Intervention | If we *wiggle* X, does Y move? | randomized dither experiments on a 200-machine fleet | **100%** (8/8 true edges, 0 fake) |

\*Graded against the hidden ground-truth plant, demo seed 7. Recall is 100% at every rung.

**Is 100% overfitting?** The thresholds were tuned while looking at seed 7, so that perfect score is optimistic. Run unchanged on **8 plants it never saw**: precision **89%**, recall **100%**, F1 **94%**, regime change found at exactly t = 7000 on all 8. The one fake edge that usually survives (*ambient temp → acoustic emission*) can't be tested at rung 3: nobody can run an experiment on the weather. (`python -m causaltwin.robustness`)

## Two traps, both defused

1. **Vibration → failure** (symptom). Strongly correlated (r = 0.30). But once bearing temperature is known, the link vanishes (partial r ≈ 0). **Caught at Rung 2.**
2. **Acoustic emission → failure** (hidden confounder: material hardness drives both). It *survives* conditioning, so no correlation tool catches it. A randomized experiment shows damping it does nothing (p = 0.15). **Caught at Rung 3.** The twin keeps it only as a *marker* of the hidden state, never as a lever.

**Live feed.** Press *Start live feed* and the simulated machine keeps running (5 machine-minutes every 2 s); the risk at the top updates from each new state. Press *Apply this fix to the machine* and the real plant gets the coolant change from that minute on: coolant rises, the bearing cools, and the risk falls from ~75% to ~3% within the hour. *Reset* goes back to minute 12 000. The causal graph and twin are not re-learned live; only the state moves.

**Bonus — dynamic graph:** when an enclosure panel is removed (t = 7000), a new edge *ambient temp → bearing temp* appears. Rolling-window discovery flags it at **t = 7000 exactly**, and the twin is fit only on data after it.

## The recommendation

> ✅ **Increase coolant flow by 75% → failure risk 88% → 39% (90% CI 32–44%).**
> Changing vibration damping: <1% effect. Changing acoustic damping: <1% effect.

Applied to the real (hidden) plant, the true risk drops from **83% → 28%**.

**Combined plan.** The twin also searches every coolant × feed combination (147 plans) and picks the cheapest that meets any target. For a stricter **30%** target no single lever is enough; the joint plan *coolant +95% and feed −20%* gets there, and cuts real risk by 60 pts (vs 54 for coolant alone). Chasing the symptom (damping vibration by 50%) changes the real risk by **0 points**.

## Validation scorecard (all numbers from the running app)

- **Graph recovery:** 100% precision and recall on the demo plant; 89% / 100% / F1 94% averaged over 8 unseen plants.
- **Held-out failure prediction** (train on minutes 0–11 000, test on the 1000 unseen minutes after, time split so nothing leaks): CausalTwin ROC-AUC **0.84** vs naive ML **0.79**. Full precision/recall/F1/confusion matrices in the app. Holding out only 80% fails honestly: after the regime change there are too few failures to re-learn the failure edge.
- **What-if accuracy:** average error in predicted *effect* of an action — CausalTwin **4.1 pts** vs naive ML **30.9 pts**.
- **Honest caveat:** the twin's *absolute* risk runs ~10 pts high (conservative). It can't see material hardness directly, only through the acoustic marker.
- **Naive ML** (gradient boosting on all sensors) is a fine alarm, but its what-if is flat: "coolant +100% → 97%" when the truth is 24%. It edits one input and holds bearing temp fixed, so it can't see effects flow through the plant.

## How it works

```
causaltwin/simulator.py    hidden "real plant": ground-truth SCM, vectorized over a fleet, supports do()-interventions
causaltwin/discovery.py    lagged partial-correlation discovery, block bootstrap confidence, rolling windows, change-point scan
causaltwin/experiments.py  randomized ±δ dither on 200 machines × 300 min → verify / refute each edge
causaltwin/twin.py         learned SCM on trusted parents only; 20 bootstrap twins × 30 noise sims → risk + 90% CI
causaltwin/recommender.py  smallest % change per lever that gets risk under target; max achievable per lever
causaltwin/baseline.py     naive ML (gradient boosting) for the correlation-trap comparison
causaltwin/scorecard.py    graph precision/recall/SHD, what-if error, real-plant decision outcomes
causaltwin/live.py         live feed: advance the plant, apply a fix, twin risk from the newest state
causaltwin/robustness.py   same code on 8 unseen plants -> results/robustness.csv
causaltwin/pipeline.py     runs the whole chain once (~25 s)
app.py                     Streamlit dashboard (5 tabs)
theme.py, DESIGN.md        visual system: colour = causal status (teal proven, amber symptom, red failure, blue new)
tests/test_pipeline.py     12 end-to-end checks that the story holds
```

Key ideas, one line each:
- **Time gives direction.** Causes act with a lag, so regressing Y_t on everything at t−1 is a conditional-independence test with the arrow already pointed.
- **Hidden drift.** Each target's own lags 2–3 are added as controls to absorb slow hidden processes (the coolant clog).
- **Randomization beats confounding.** A coin-flip dither can't be correlated with any hidden cause, so its effect is causal by construction.
- **Interventions don't compound.** The twin tracks each variable's *natural* value separately from its intervened value.

## Run it

```powershell
python -m streamlit run app.py
```

```powershell
python -m tests.test_pipeline
```

Needs Python 3.10+ with numpy, pandas, scipy, scikit-learn, networkx, streamlit and plotly.

## 3-minute demo script

0. **Live feed (40 s), at the top.** Start live feed, let the risk climb for a few ticks, press *Apply this fix*, and watch coolant jump, bearing temp fall and the risk drop under the target. Reset before the tabs.
1. **Tab 1 The alarm (30 s).** "2 a.m. Alarm: 88% risk, vibration 2.5σ high. Instinct says: replace the bearing." Point out the maintenance and panel-removed markers.
2. **Tab 2 Find the cause (60 s).** Read the three numbered steps. Pick *Proven causes + every coincidence* → the hairball; back to *Proven causes* → 8 clean links. "Vibration was explained away by bearing temp. Acoustic noise survived, but our experiment on 200 machines refuted it (red)." Toggle *Reveal the hidden factor*. Then *How the links changed over time*: slide past minute 7000 and the blue ambient link appears.
3. **Tab 3 Try a fix (40 s).** Damp vibration 50% → twin: no change. Naive ML: barely moves either, and it can't tell you why. Raise coolant to +75% → bearing temp curve drops, hazard follows. Toggle *reveal ground truth*.
4. **Tab 4 What to do (40 s).** The teal headline, the two-step "why this works", "why not the obvious fixes". Drag the target to 30% → the joint plan (coolant + feed) appears; toggle *Check it on the real machine*.
5. **Tab 5 Proof it works (20 s).** 14% → 89% → 100% real links, 94% on 8 unseen machines. Effect error 4 pts vs 31. Held-out ROC-AUC 0.84 vs 0.79. Real plant: our fix −54 pts; damping vibration: 0.

**Closing line:** "Don't just predict the failure. Know the cause, test it, then fix it."
