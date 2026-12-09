import numpy as np
import time
import os
from transit import make_times, simulate, fit, fisher
from agent import make_windows, all_window_fishers, make_prior, score, my_beam, my_uniform, my_random



def one_trial(seed, theta_true, times, sigma, start):

    ret = {}

    y = simulate(theta_true, times, sigma, seed=seed)
    r = fit(times, y, sigma, start)
    F = fisher(r.jac)

    base = {
        "x": r.x,
        "success": r.success,
        "at_bound": r.active_mask != 0,
        "chi2": 2 * r.cost,
    }

    sign, logdet = np.linalg.slogdet(F)

    if sign <= 0:
        nan5 = np.full(len(theta_true), np.nan)
        return {**base, "std": nan5, "z": nan5.copy(), "valid": False}

    std = np.sqrt(np.diag(np.linalg.inv(F)))

    if not np.all(np.isfinite(std)):               
        nan5 = np.full(len(theta_true), np.nan)
        return {**base, "std": nan5, "z": nan5.copy(), "valid": False}
    
    z = (r.x - theta_true)/ std

    return {
        **base, 
        "std": std, 
        "z": z, 
        "valid": True
    }

def run_coverage(n_seeds, theta_true, times, sigma, start):
    keys = ["x", "std", "z", "success", "at_bound", "chi2", "valid"]
    out = {key: [] for key in keys}                

    t_start = time.perf_counter()
    for seed in range(n_seeds):
        trial = one_trial(seed, theta_true, times, sigma, start)
        for key in keys:
            out[key].append(trial[key])

        if (seed + 1) % 50 == 0:
            print(f"  {seed + 1}/{n_seeds} done, {time.perf_counter() - t_start:.0f} s")

    return {key: np.array(vals) for key, vals in out.items()}

def summarise(res):
    names = ["k", "b", "a_Rs", "P", "t_0"]
    n = len(res["valid"])

    hit_bound = res["at_bound"].any(axis=1)                 
    ok = res["valid"] & res["success"] & ~hit_bound
    print(f"\n{ok.sum()}/{n} trials usable")
    print(f"  fit not successful: {(~res['success']).sum()}")
    print(f"  Fisher inverse failed: {(~res['valid']).sum()}")
    print(f"  on a bound: {hit_bound.sum()}   per parameter:",
          dict(zip(names, res["at_bound"].sum(axis=0).tolist())))

    z = res["z"][ok]       
    cov1 = np.mean(np.abs(z) < 1, axis=0)                                 
    cov2 = np.mean(np.abs(z) < 2, axis=0)
    print(f"\n{'param':6s} {'|z|<1':>7s} {'|z|<2':>7s} {'mean z':>8s} {'std z':>7s}")
    print(f"{'ideal':6s} {0.683:7.3f} {0.954:7.3f} {0.0:8.2f} {1.0:7.2f}")
    for i, name in enumerate(names):
        print(f"{name:6s} {cov1[i]:7.3f} {cov2[i]:7.3f} {z[:, i].mean():8.2f} {z[:, i].std():7.2f}")

    se = np.sqrt(0.683 * 0.317 / ok.sum())
    print(f"\nnoise on |z|<1 coverage: about +/- {se:.3f} (so {0.683 - 2*se:.2f}-{0.683 + 2*se:.2f} is consistent with honest errors)")

def main():
    theta_true = np.array([0.1, 0.3, 8.0, 3.0, 1.5])
    sigma = 1e-3
    times = make_times(3.0, n_periods=3, cadence=0.0025)
    n_seeds = 500

    res = run_coverage(20, theta_true, times, sigma, theta_true)
    for key, val in res.items():
        print(f"{key:9s} shape {val.shape}  dtype {val.dtype}")
    print("seed 0 z matches single trial:", np.round(res["z"][0], 4))

    summarise(res)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "coverage.npz"), **res,
             theta_true=theta_true, sigma=sigma, n_seeds=n_seeds)

if __name__ == "__main__":
    main()