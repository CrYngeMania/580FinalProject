import numpy as np
import time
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

def policy_curve(policy, budgets, base):

    results = []

    for n in budgets:
        _, _, _, s = policy(n)
        results.append(s-base)
    
    return np.asarray(results)

def random_curve(f0, stack, avail, budgets, n_seeds, base):

    res = np.zeros((len(budgets), n_seeds))

    for row, n in enumerate(budgets):
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            chosen, order, F, s = my_random(f0, stack, n, avail, rng)

            gained = s - base
            res[row][seed] = gained
    
    p10, median, p90 = np.percentile(res, [10, 50, 90], axis=1)

    return {
        "all": res,
        "mean":res.mean(axis=1),
        "p10": p10, 
        "median": median, 
        "p90": p90
    }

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
    beam = policy_curve(lambda b: my_beam(f0, stack, b, 5, avail), budgets, base)
    uniform = policy_curve(lambda b: my_uniform(f0, stack, b, avail), budgets, base)

    print("greedy gains, budgets 1-6:", np.round(greedy[:6], 3))
    print(f"budget 4: {greedy[3]:.2f}   expect ~48.19")
    print(f"budget 6: {greedy[5]:.2f}   expect ~50.52")
    print(f"budget 30: {greedy[-1]:.2f}   (should stop growing after 18 informative windows)")
    print("testing uniform")
    print(f"budget 30: {uniform[-1]:.2f}")
    print("testing beam")
    print(f"budget 30: {beam[-1]:.2f}")

    diff = beam - greedy
    print(f"beam - greedy: max {diff.max():.2e}, min {diff.min():.2e}")
    if np.any(np.abs(diff) > 1e-9):
        print("  budgets where they differ:", budgets[np.abs(diff) > 1e-9])

    print("uniform, budgets 1-19 all zero:", np.allclose(uniform[:19], 0.0))
    print("uniform nonzero at budgets:", budgets[uniform > 1e-9])
    print("greedy, budgets 15-22:", np.round(greedy[14:22], 3))

    n_seeds = 500
    t = time.perf_counter()
    rand = random_curve(f0, stack, avail, budgets, n_seeds, base)
    print(f"\nrandom_curve: {time.perf_counter() - t:.1f} s")

    allg = rand["all"]
    print("shape of 'all':", allg.shape, "  expect", (len(budgets), n_seeds))
    print("no negative gains:", np.all(allg >= -1e-9))
    print("p10 <= median <= p90 everywhere:",
          np.all(rand["p10"] <= rand["median"]) and np.all(rand["median"] <= rand["p90"]))

    # hit rate: any informative window gives a positive gain
    hit = (allg > 1e-9).mean(axis=1)
    theory = np.array([1 - np.prod([(342 - j) / (360 - j) for j in range(n)]) for n in budgets])
    print(f"budget 6: mean {rand['mean'][5]:.2f} (earlier ~3.69), hit rate {hit[5]:.3f} (theory {theory[5]:.3f})")
    print(f"hit rate vs theory, worst gap over all budgets: {np.max(np.abs(hit - theory)):.3f}  (expect < ~0.06)")

    first = budgets[rand["median"] > 1e-9]
    print("first budget with median > 0:", first[0] if len(first) else "none", "  (theory predicts 14)")

    print("random never beats the planner:", np.all(allg.max(axis=1) <= greedy + 1e-9))
    print("budget 30: mean", round(rand["mean"][-1], 2), " median", round(rand["median"][-1], 2),
          " p90", round(rand["p90"][-1], 2), "  vs planner", round(greedy[-1], 2))


# saving
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "gain_vs_budget.npz")

    np.savez(
        out_path,
        budgets=budgets,
        greedy=greedy,
        beam=beam,
        uniform=uniform,
        rand_mean=rand["mean"],
        rand_median=rand["median"],
        rand_p10=rand["p10"],
        rand_p90=rand["p90"],
        rand_all=rand["all"],
        base=base,
        n_seeds=n_seeds,
        beam_width=5,
    )

    saved = np.load(out_path)
    print(f"\nsaved to {out_path}")
    print("keys:", saved.files)
    print("greedy matches after reload:", np.array_equal(saved["greedy"], greedy))
    print("rand_all shape after reload:", saved["rand_all"].shape)

if __name__ == "__main__":
    main()