import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

jax.config.update("jax_enable_x64", True)

#trapezoidal model, rough approximation of light curve around planet
#uses actual distances, converts to find flux and goes from there
#Make sure I know what's going on here so I can explain it for presentation

def safe_sqrt(x):
    ok = x > 0
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1.0)), 0.0)

def model(k, b, a_Rs, P, t, t_0):

    s = t - t_0
    dist = jnp.abs((s + P/2) % P - P/2)

    t_total = (P/jnp.pi) * safe_sqrt((1 + k)**2 - b**2) / a_Rs
    t_flat  = (P/jnp.pi) * safe_sqrt((1 - k)**2 - b**2) / a_Rs
    dep = k**2
    ing = (t_total - t_flat)/2

    ing_ok = ing > 1e-8
    ing_safe = jnp.where(ing_ok, ing, 1.0)

    flux = jnp.where((dist > (t_total/2)), 1, 
                     jnp.where((dist < (t_flat/2)), 1 - dep, 1-(dep * ((t_total/2 - dist)/ing_safe))))

    return flux

@jax.jit
def model_vec(theta, t):
    k, b, a_Rs, P, t_0 = theta
    return model(k, b, a_Rs, P, t, t_0)

@jax.jit
def jacobian(params, times):
    jacob = jax.jacfwd(model_vec, argnums=0)(params, times)
    return jacob

def fisher(jacob, sigma = 1):
    return (jacob.T @ jacob)/sigma**2

def residual_jac(theta, times, fluxes, sigma):
    J = jacobian(theta, times)
    return np.asarray(-J / sigma, dtype=np.float64)

def residuals(theta, times, fluxes, sigma):
    return np.asarray(((fluxes - model_vec(theta, times))/sigma), dtype=np.float64)

def default_bounds(theta_0):
    P0, t00 = theta_0[3], theta_0[4]
    lower = np.array([0.005, 0.0,  2.0, 0.95 * P0, t00 - P0 / 2])
    upper = np.array([0.3,   1.3, 50.0, 1.05 * P0, t00 + P0 / 2])
    return lower, upper

def fit(times, fluxes, sigma, theta_0, bounds=None):
    times  = np.asarray(times,  dtype=np.float64)
    fluxes = np.asarray(fluxes, dtype=np.float64)
    theta_0 = np.asarray(theta_0, dtype=np.float64)

    lower, upper = default_bounds(theta_0) if bounds is None else bounds

    margin = 1e-6 * (upper - lower)
    theta_0 = np.clip(theta_0, lower + margin, upper - margin)
    fitted = least_squares(residuals, theta_0, jac=residual_jac, args=(times, fluxes, sigma), bounds=(lower, upper), x_scale="jac", method="trf")
    return fitted

def check_fit(result, times, fluxes, sigma, theta_0=None, theta_true=None):
    theta = result.x
    n_params = len(theta)
    k, b = theta[0], theta[1]

    model_flux = np.asarray(model_vec(theta, times))
    r = result.fun                                   # (data - model) / sigma

    out = model_flux == 1.0                          # model predicts no dip here
    inn = ~out
    n_out, n_in = out.sum(), inn.sum()

    chi2_fit  = 2 * result.cost
    chi2_flat = np.sum(((fluxes - 1.0) / sigma) ** 2)   # a model with no transit at all

    # "recovered": did the fit actually explain the data?
    if theta_true is not None:      # synthetic data: compare with the truth
        chi2_ref = np.sum(((fluxes - np.asarray(model_vec(theta_true, times))) / sigma) ** 2)
        recovered = bool(chi2_fit <= chi2_ref + 25)
    else:                           # real data: did it beat the flat line by a lot?
        recovered = bool((1 - chi2_fit / chi2_flat) > 0.5)

    out_dict = {
        "converged": result.success,
        "at_bound": result.active_mask != 0,
        "has_transit": b < 1 + k,
        "reduced_chi2": chi2_fit / (len(r) - n_params),
        "chi2_out": np.sum(r[out] ** 2) / n_out if n_out > 0 else np.nan,
        "chi2_in": np.sum(r[inn] ** 2) / (n_in - n_params) if n_in > n_params else np.nan,
        "scatter_out_in_sigma": np.std(r[out]) if n_out > 1 else np.nan,
        "frac_in_transit": n_in / len(times),
        "explained": 1 - chi2_fit / chi2_flat,
        "recovered": recovered,
    }

    if theta_0 is not None:
        lo, hi = default_bounds(np.asarray(theta_0, dtype=np.float64))
        out_dict["shift_frac_of_bounds"] = np.abs(theta - theta_0) / (hi - lo)

    return out_dict

def make_times(P, n_periods=3, cadence=0.0025, start=0.0):
    # evenly spaced observation times in days, covering n_periods orbits
    return np.arange(start, start + n_periods * P, cadence, dtype=np.float64)

def simulate(theta, times, sigma, seed=0, return_clean=False):
    theta = np.asarray(theta, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    k, b, a_Rs, P, t_0 = theta

    if not (0 < k < 1 and 0 <= b < 1 + k and a_Rs > 1 and P > 0):
        raise ValueError(f"invalid parameters (no transit possible): {theta}")

    clean = np.asarray(model_vec(theta, times), dtype=np.float64)
    if np.all(clean == 1.0):
        raise ValueError("no points fall inside a transit; check times, t_0, and P")

    rng = np.random.default_rng(seed)
    noisy = clean + rng.normal(0.0, sigma, size=clean.shape)

    return (noisy, clean) if return_clean else noisy

#TEST CODE

theta_true = np.array([0.1, 0.3, 8.0, 3.0, 1.5])

# ~10 days at ~3.6 minute spacing, covering three transits (at 1.5, 4.5, 7.5)
times = np.linspace(0.0, 10.0, 4000)

sigma = 1e-3

def make_data(theta, times, sigma, noise=True, seed=0):
    flux = np.asarray(model_vec(theta, times), dtype=np.float64)
    if noise:
        rng = np.random.default_rng(seed)
        flux = flux + rng.normal(0.0, sigma, size=flux.shape)
    return flux

flux_clean = make_data(theta_true, times, sigma, noise=False)
flux_noisy = make_data(theta_true, times, sigma, noise=True, seed=0)

theta_start = np.array([0.12, 0.35, 7.5, 3.01, 1.52])
