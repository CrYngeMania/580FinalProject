import numpy as np
import os
from transit import make_times, default_bounds
from agent import make_windows, all_window_fishers, make_prior, score, my_beam, my_uniform, my_random



def gain(f0, stack, idx, base):

    idx = np.asarray(idx, dtype=int)

    sch_gain = score(f0 + stack[idx].sum(axis=0)) - base

    return float(sch_gain)

def greedy_curve(f0, stack, avail, budgets, base):

    chosen, order, F, s = my_beam(f0, stack, max(budgets), 1, avail)
    order = np.asarray(order)
    results = []

    for n in budgets:
        n_gain = gain(f0, stack, order[:n], base)
        results.append(n_gain)


    return np.asarray(results)

def policy_curve():
    return None

def random_curve():
    return None

def main():

    theta_true = np.array([0.1, 0.3, 8.0, 3.0, 1.5])
    sigma = 1e-3
    times = make_times(3.0, n_periods=3, cadence=0.0025)
    windows = make_windows(times, 0.025)
    stack = np.asarray(all_window_fishers(theta_true, windows, sigma))
    f0 = make_prior(*default_bounds(theta_true))
    base = float(score(f0))
    avail = np.arange(len(windows))
    budgets = np.arange(1, 31)

    print(f"prior score (base): {base:.4f}   expect 6.8097")

    greedy = greedy_curve(f0, stack, avail, budgets, base)
    print("greedy gains, budgets 1-6:", np.round(greedy[:6], 3))
    print(f"budget 4: {greedy[3]:.2f}   expect ~48.19")
    print(f"budget 6: {greedy[5]:.2f}   expect ~50.52")
    print(f"budget 30: {greedy[-1]:.2f}   (should stop growing after 18 informative windows)")


if __name__ == "__main__":
    main()