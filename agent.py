from transit import model_vec, jacobian, fisher, fit, check_fit, default_bounds, simulate, make_times
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

#Candidate windows

def make_windows(times, length):
    times = np.asarray(times, dtype=np.float64)
    steps = np.diff(times)
    cadence = np.median(steps)

    if not np.allclose(steps, cadence, rtol=1e-6, atol=1e-12):
        raise ValueError("times must be evenly spaced")

    n = int(round(length/cadence))

    if n < 1:
        raise ValueError("window length is shorter than one cadence step")

    n_windows = len(times)//n
    windows = times[: n_windows * n].reshape(n_windows, n)
    return windows

#Information

def window_fisher(theta, window, sigma):
    jac = jacobian(theta, window)
    fish = fisher(jac, sigma)
    return fish

def all_window_fishers(theta, windows, sigma):
    return jax.vmap(window_fisher, in_axes=(None, 0, None))(theta, jnp.asarray(windows), sigma)

def make_prior(lower, upper):
    width = (np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64)) / np.sqrt(12.0)
    return np.diag(1.0 / width**2)

#D-Optimal design
def score(fish):
    sign, logdet = np.linalg.slogdet(fish)
    return np.where(sign > 0, logdet, -np.inf)

def uncertainty(fish):
    fish = np.asarray(fish, dtype=np.float64)

    ret = {}
    sign, logdet = np.linalg.slogdet(fish)

    if sign <= 0:
        ret["logdet"] = np.nan
        ret["std"] = np.full(fish.shape[0], np.nan)
        return ret

    cov = np.linalg.inv(fish)
    diag = np.diag(cov)
    std = np.sqrt(diag)
    ret["logdet"] = logdet
    ret["std"] = std

    return ret

#Environment --> figure this out later, maybe class?

def observe():
    #give real data version ig
    return None

#beliefs

def priors(stds):

    stds = np.asarray(stds, dtype=np.float64)

    if np.any(stds <= 0):
        raise ValueError(f"stds must all be positive, got {stds}")

    n = len(stds)
    matrix = np.zeros((n, n))    
    for i in range(n):
        matrix[i][i] = 1/stds[i]**2

    return matrix

def init_belief(theta_true, rng, scale=1.0, prior_factor=3.0):

    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")

    k, b, a_Rs, P, t_0 = theta_true

    base_errors = np.array([0.05 * k, 0.15, 0.10 * a_Rs, 0.003, 0.02])
    sig = scale * base_errors

    est = theta_true + rng.normal(0.0, sig)

    est[0] = np.clip(est[0], 0.005, 0.3)
    est[1] = np.clip(est[1], 0.0, 1.0 + est[0] - 0.01)    
    est[2] = np.clip(est[2], 2.0, 50.0)                    
    est[3] = max(est[3], 1e-3)    

    prior_width = prior_factor * scale * np.array([0.05 * est[0], 0.15, 0.10 * est[2], 0.003, 0.02])

    return est, prior_width

def update_belief():
    return None

#Policies

def my_beam(f_base, stack, budget, beam_width, avail):
    
    stack = np.asarray(stack)
    budget = min(budget, len(avail))
    f_base = np.asarray(f_base, dtype=np.float64)
    beam = [(frozenset(), (), f_base, float(score(f_base)))]

    for _ in range(budget):
        children = {}
        for chosen, order, F, s in beam:
            cand = [i for i in avail if i not in chosen]

            for window in cand:
                new = chosen | {window}
                if new in children:
                    continue
                new_order = order + (window,)
                new_f = F + stack[window]
                new_score = float(score(new_f))
                children[new] = (new, new_order, new_f, new_score)

        beam = sorted(children.values(), key=lambda e: e[3], reverse=True)[:beam_width]

    return beam[0]

def my_uniform(f_base, stack, budget, avail):

    stack = np.asarray(stack)
    budget = min(budget, len(avail))
    f_base = np.asarray(f_base, dtype=np.float64)
    avail = np.asarray(avail)

    pos_init = np.linspace(0, len(avail) - 1, budget)
    pos_round = np.unique(np.round(pos_init).astype(int))

    windows = avail[pos_round]

    order = tuple(windows)
    f = f_base + stack[windows].sum(axis=0)
    s = float(score(f))
    return (frozenset(windows), order, f, s)

def my_random(f_base, stack, budget, avail, rng):
    
    stack = np.asarray(stack)
    budget = min(budget, len(avail))
    f_base = np.asarray(f_base, dtype=np.float64)
    avail = np.asarray(avail)

    windows = rng.choice(avail, size=budget, replace=False)

    order = tuple(windows)
    f = f_base + stack[windows].sum(axis=0)
    s = float(score(f))
    return (frozenset(windows), order, f, s)
