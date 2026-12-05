# CausalTwin

**Live demo:** https://causaltwin.up.railway.app (the first load takes about 30 seconds)

Most predictive maintenance tools tell you a machine is about to fail. This project tries to answer the next question: what should you actually change to stop it?

It looks at a machine's sensor data, works out which readings really cause failures and which ones just happen to move along with them, and then lets you test a fix on a software copy of the machine before you touch the real one.

## The problem it solves

Say an alarm goes off: there's a high chance the machine fails in the next hour, and vibration is way up. The obvious move is to replace the bearing. You do, and the machine fails again anyway.

That's because vibration was only a symptom. The bearing was overheating because the coolant line was slowly clogging. A normal machine learning model can't tell the difference, because both vibration and coolant flow are linked to failures in the data. It only knows what tends to happen together, not what causes what.

## How it works

1. **Read the sensors.** Coolant flow, bearing temperature, vibration, acoustic noise, feed rate, spindle load, power and room temperature, once a minute.
2. **Find the real causes.** It filters the links between sensors in three rounds:
   - Which sensors rise and fall together? (lots of links, most of them coincidences)
   - Which links still hold once you account for everything else? (vibration drops out here)
   - Which links survive a small randomized experiment? (acoustic noise drops out here: it only looked linked because a hidden factor, material hardness, drives both it and failures)
3. **Build a digital twin.** A simple model of the machine that uses only the proven causes.
4. **Estimate the risk.** The twin replays the next hour many times and counts how often the machine fails.
5. **Try fixes safely.** Change a setting on the twin and see what happens to the risk.
6. **Recommend the smallest fix** that brings the risk under a safety target, and explain why the obvious fixes won't work.

It also notices when the machine itself changes. In the demo, a panel is removed partway through and room temperature starts affecting the bearing. CausalTwin spots the new link at the exact minute it appears and only learns from data after that point.

## About the data

The demo runs on a simulated CNC machine, not a real one. That's deliberate: because we wrote the simulator, we know the true causes and can check whether CausalTwin finds them. With real equipment you'd feed in live sensor data instead. The experiment step would then mean making small, safe adjustments on the real machine, and you'd lose the ability to compare against a known right answer.

## Results on the demo machine

- **Recommended fix:** raise coolant flow by 75%. The twin predicts the risk drops from 88% to 39%. On the simulated machine, the real risk goes from 83% to 28%.
- **The obvious fix:** damping vibration by 50% changes the real risk by 0 points.
- **Finding the causes:** after the three rounds, 100% of the links it keeps are real (14% after round one, 89% after round two). It finds every real link each time.
- **New machines it never saw:** the settings were tuned on one simulated machine, so I also ran the exact same code on 8 others. It found every real link on all of them and averaged 89% precision (94% F1). The one wrong link it usually keeps is room temperature affecting acoustic noise, which round three can't test, because you can't run an experiment on the weather.
- **Predicting what a fix will do:** the twin's predictions are off by about 4 points on average, compared with about 31 points for a standard machine learning model.
- **Predicting failures on unseen data:** trained on the first 11,000 minutes and tested on the 1,000 after that, the twin scores 0.84 ROC-AUC against 0.79 for the standard model.
- **Combining fixes:** if you want the risk under 30%, no single change gets there. The twin searches combinations and suggests raising coolant 95% and cutting feed rate 20%.

One limitation: the twin's risk numbers run about 10 points higher than the truth, because it can't see material hardness directly.

## The dashboard

There's a Streamlit app with:

- a **live feed** at the top: start it and the machine keeps running, apply the fix and watch the risk fall, reset to go back
- **The alarm:** current sensor readings and history
- **Find the cause:** the cause-and-effect map and how each link was tested
- **Try a fix:** sliders that run changes through the twin
- **What to do:** the recommendation and the reasoning behind it
- **Proof it works:** every number above, checked against the simulator

## Running it

You'll need Python 3.10 or newer.

```
pip install -r requirements.txt
python -m streamlit run app.py
```

The first load takes about 25 seconds while it runs the analysis.

To run the tests:

```
python -m tests.test_pipeline
```

To redo the check on the 8 extra machines (takes a couple of minutes):

```
python -m causaltwin.robustness
```

## Project layout

```
app.py                     the dashboard
theme.py, DESIGN.md        colours, fonts and layout rules
causaltwin/simulator.py    the simulated machine (the "ground truth")
causaltwin/discovery.py    finding links between sensors
causaltwin/experiments.py  the randomized experiments
causaltwin/twin.py         the digital twin
causaltwin/recommender.py  picking the smallest fix, single or combined
causaltwin/baseline.py     a standard ML model to compare against
causaltwin/scorecard.py    all the accuracy checks
causaltwin/live.py         the live feed
causaltwin/robustness.py   the 8-machine check
causaltwin/pipeline.py     runs everything in order
tests/test_pipeline.py     end-to-end tests
```

## Deploying

The live version is hosted on [Railway](https://railway.com) at https://causaltwin.up.railway.app. To deploy your own copy:

1. Fork or push this repo to your GitHub account.
2. In Railway, create a new project and choose **Deploy from GitHub repo**.
3. Railway installs everything from `requirements.txt` and uses Python 3.10 from `.python-version`.
4. Under **Settings → Deploy**, set the custom start command:

   ```
   python -m streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --theme.base light --theme.primaryColor '#0E6F66' --theme.backgroundColor '#F2F4F1' --theme.secondaryBackgroundColor '#E6EAE5' --theme.textColor '#17231F' --theme.borderColor '#DCE1DC' --theme.baseRadius 0.6rem --client.toolbarMode minimal --browser.gatherUsageStats false
   ```

   The `--server` options are required so Railway can reach the app. The `--theme` options only set the colours.
5. Optionally set the healthcheck path to `/_stcore/health`.
6. Under **Settings → Networking**, click **Generate Domain** to get a public link.

The first visit after a deploy takes about 25 seconds while the analysis runs. Each visitor gets their own live feed.
