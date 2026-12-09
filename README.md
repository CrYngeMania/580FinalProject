# Catching an "Invisible" Planet: How Star Brightness Reveals Exoplanets and When to Observe Them

Code, results, and figures created for a CS 580 Final Project and poster presentation, given Dec. 9 2026.

![Transit model](figures/trapezoid.png)

## Contents

When observing other stars, one can notice a small dip in the brightness of the star for a short period of time; in this way, we are able to identify exoplanets, or planets from other solar systems, and use the light curves, those dips in brightness, to be able to learn about those planets. In this project, we:

1. **Fit a 5-parameter trapezoid** to the dip (planet size `k`, where the planet passes in front of the star `b`, orbit size `a/R*`, period `P`, mid-dip time `t0`), with error bars from the Fisher information matrix.
2. **Test the error bars** on 500 simulated data sets, finding that `b` and
   `a/R*` trade off along a curved valley.
3. **Fit real NASA Kepler data** for HAT-P-7 b and compares the result with
   published values (Esteves et al. 2015).
4. **Plan observations:** Assuming that observations windows (36 minutes), are limited, create an agent to know when to observe to see the light curve dip, using greedy / beam search, and then comparing those results with uniform and random observations.

## Files

| File | What it does |
|---|---|
| `transit.py` | Trapezoid model (JAX), fitting (`scipy.optimize.least_squares`), Fisher matrix, simulated data |
| `agent.py` | Observation windows, information scores, and the three scheduling policies |
| `exp_cover.py` | Experiment: error-bar coverage over 500 simulated fits → `results/coverage.npz` |
| `exp_gain_budget.py` | Experiment: information vs number of observations → `results/gain_vs_budget.npz` |
| `display.ipynb` | Downloads the Kepler data and fits HAT-P-7 b → `results/hatp7_fit.npz` |
| `figures.ipynb` | Makes every poster figure from `results/` → `figures/` |
| `test.py`, `agent_test.py` | Checks for the model, Fisher matrices, and search policies |

## How to run

Requires Python 3.15.

```bash
pip install -r requirements.txt

python exp_cover.py          # coverage experiment
python exp_gain_budget.py    # planner vs baselines
python agent_test.py         # optional: run the checks
```

Then run `display.ipynb` (needs internet to download the Kepler data) and `figures.ipynb`. 
`results/` are included, so running `figures.ipynb` alone remakes the figures.

## Basic Results

- Some planet properties can only be measured together; crossing path and orbit size trade off, so the data can’t separate them. 
- Error bars can be confidently wrong: they measure noise, not a too-simple model.
- Where you look matters more than frequency: 4 planned observations were more successful than 30 evenly spaced observations.


## Data and references

- Kepler Quarter 4 light curve of HAT-P-7, NASA Kepler mission, via MAST
  (downloaded with `lightkurve`).
- Esteves, Mooij & Jayawardhana 2015, ApJ 804, 150.

## Author

Jaina Meador, BYU, CS 580, Fall 2026