import numpy as np, jax
import matplotlib.pyplot as plt
from transit import make_times, jacobian, fisher, default_bounds
from agent import make_windows, window_fisher, all_window_fishers, make_prior, score

theta = np.array([0.1, 0.3, 8.0, 3.0, 1.5])
sigma = 1e-3
times = make_times(3.0, n_periods=3, cadence=0.0025)
windows = make_windows(times, 0.025)
print(windows.shape)                                          # (360, 10)
print(np.array_equal(windows.ravel(), times[:windows.size]))  # True

stack = all_window_fishers(theta, windows, sigma)
print(stack.shape)                                            # (360, 5, 5)
loop = np.stack([np.asarray(window_fisher(theta, w, sigma)) for w in windows])
print(np.abs(np.asarray(stack) - loop).max())                 # about 0

full = np.asarray(fisher(jacobian(theta, windows.ravel()), sigma))
tot = np.asarray(stack.sum(axis=0))
print(np.abs(tot - full).max() / np.abs(full).max())          # about 1e-12 or smaller

lower, upper = default_bounds(theta)
F_prior = make_prior(lower, upper)
print(float(score(F_prior)))                                  # finite
gains = np.asarray(jax.vmap(score)(F_prior + stack)) - float(score(F_prior))
print(gains.min() >= -1e-9)                                   # True

plt.plot(windows[:, 0], gains, ".-")
plt.xlabel("window start (days)"); plt.ylabel("score gain over the prior alone")
plt.show()